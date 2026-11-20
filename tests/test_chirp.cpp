#include <polygnition/chirp.hpp>
#include <array>
#include <cmath>
#include <complex>
#include <numbers>
#include <type_traits>

namespace poly = polygnition::polynomial;
using C = std::complex<double>;

int main() {
  // Three bins need an eight-point convolution. Complex coefficients and a
  // rotated origin distinguish the sign and order of the returned bins.
  constexpr double h = 0.86602540378443864676, s = 0.70710678118654752440;
  constexpr auto plan = poly::prepare_chirp_points<3>(C{0.5, h}, C{s, s});
  constexpr auto p = poly::polynomial_t<C, 4>{C{1, -2}, C{3, 1}, C{}, C{-1, 1}, C{4, 0}};
  constexpr auto samples = plan(p, C{0, 1});
  static_assert(samples[0].real() > 4.999999 && samples[0].real() < 5.000001);
  // A prime-length grid must preserve every bin, including the mirrored
  // portion of the chirp. Compare to independent complex Horner evaluation.
  auto grid = poly::prepare_chirp_points<97>();
  auto values = grid(p, C{0.75, 0.25});
  for (std::size_t k = 0; k < values.size(); ++k) {
    auto angle = 2 * std::numbers::pi * k / values.size();
    auto z = C{0.75, 0.25} * std::polar(1., angle);
    if (std::abs(values[k] - poly::evaluate(poly::horner, p, z)) > 3e-13)
      return 1;
  }
  for (std::size_t k = 0; k < samples.size(); ++k) {
    auto z = C{0, 1} * std::polar(1., 2 * std::numbers::pi * k / 3);
    if (std::abs(samples[k] - poly::evaluate(poly::horner, p, z)) > 5e-14)
      return 1;
  }
}
