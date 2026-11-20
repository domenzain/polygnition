#include <polygnition/barycentric.hpp>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace poly = polygnition::polynomial;

int main() {
  // Two calibration runs share the same nonuniform sensor locations.
  constexpr auto nodes = std::array{-2., 0., 1., 3.};
  constexpr auto grid = poly::prepare_barycentric(nodes);
  static_assert(grid(std::array{4., 0., 1., 9.}, 0.5) > 0.249999);
  const auto square = std::array{4., 0., 1., 9.};
  const auto line = std::array{-5., 1., 4., 10.};
  if (grid(square, 3.) != 9. || grid(line, -2.) != -5. ||
      std::abs(grid(square, 0.5) - 0.25) > 1e-13 ||
      std::abs(grid(line, 0.5) - 2.5) > 1e-13) return 1;
  if (grid(line, std::nextafter(0., 1.)) != 1.) return 2;
  if (poly::prepare_barycentric(std::array{2.})(std::array{7.}, 5.) != 7.) return 3;
  // Both interpolation weights are nonzero here. A constant at the top of the
  // working range must survive the numerator sum.
  const auto extreme = std::numeric_limits<long double>::max();
  const auto pair = poly::prepare_barycentric(std::array{-1.L, 1.L});
  if (pair(std::array{extreme, extreme}, 0.L) != extreme) return 7;
  // Cubing a coordinate difference on this grid overflows binary64.
  const auto wide = poly::prepare_barycentric(std::array{0., 1e150, 2e150, 3e150});
  if (std::abs(wide(std::array{0., 1., 4., 9.}, 1.5e150) - 2.25) > 1e-13) return 4;
  try { (void)poly::prepare_barycentric(std::array{1., 1.}); return 5; }
  catch (const std::invalid_argument &) {}
  try {
    (void)poly::prepare_barycentric(std::array{1., std::numeric_limits<double>::infinity()});
    return 6;
  } catch (const std::invalid_argument &) {}
}
