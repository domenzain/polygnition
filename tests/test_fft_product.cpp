#include <polygnition/fft_product.hpp>
#include <cmath>
#include <complex>

namespace poly = polygnition::polynomial;
using C = std::complex<double>;

constexpr std::array fourth_roots{C{1, 0}, C{0, 1}, C{-1, 0}, C{0, -1}};
constexpr auto small = poly::prepare_fft_product<3>(fourth_roots);
static_assert(small(poly::literal<1, 2>(), poly::literal<3, 4>()) ==
              poly::polynomial_t<double, 2>{3., 10., 8.});

int main() {
  // Padding prevents high powers from wrapping into the constant coefficient.
  auto plan = poly::prepare_fft_product<6>();
  poly::polynomial_t<double, 3> a{2, 0, -1, 3};
  poly::polynomial_t<double, 2> b{4, 0, 5};
  auto product = plan(a, b);
  double expected[]{8, 0, 6, 12, -5, 15};
  for (int i = 0; i < 6; ++i)
    if (std::abs(product[i] - expected[i]) > 1e-13) return 1;
  // Preserve phase for complex-valued impulse responses.
  poly::polynomial_t<C, 1> c{C{1, 1}, C{0, 2}};
  auto complex_product = plan(c, c);
  C square[]{C{0, 2}, C{-4, 4}, C{-4, 0}};
  for (int i = 0; i < 3; ++i)
    if (std::abs(complex_product[i] - square[i]) > 1e-13) return 2;
  auto constant = poly::prepare_fft_product<0>()(poly::literal<3>(), poly::literal<4>());
  if (constant[0] != 12.) return 3;
}
