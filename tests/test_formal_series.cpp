#include <cmath>
#include <limits>
#include <polygnition/series.hpp>
#include <stdexcept>

namespace p = polygnition::polynomial;
using series = p::taylor_series<double, 5>;
constexpr series z{0, 0, 0, 0, 1, 0};

// Beer–Lambert attenuation: if 1-z is the through-transmission,
// exp(-depth) recovers it, and half the path transmits its square root.
constexpr auto depth = -p::series_log(1.0 - z);
static_assert(depth.coeff(1) == 1 && depth.coeff(2) == .5);
constexpr auto transmitted = p::series_exp(-depth);
static_assert(transmitted.coeff(0) == 1 && transmitted.coeff(1) == -1);
constexpr bool within(double value, double expected, double tolerance) {
  return value >= expected - tolerance && value <= expected + tolerance;
}
constexpr auto half_path = p::series_power(1.0 - z, 0.5);
static_assert(within(half_path.coeff(3), -1. / 16., 3e-16));
static_assert([] {
  auto const residual = half_path * half_path - (1.0 - z);
  for (double coefficient : residual)
    if (!within(coefficient, 0., 1e-15))
      return false;
  return true;
}());
static_assert(p::series_exp(p::taylor_series<float, 0>{0}).coeff(0) == 1);
static_assert(p::series_log(p::taylor_series<float, 0>{1}).coeff(0) == 0);

static_assert(p::series_power(1.0 + z, 1) == 1.0 + z);
static_assert(p::series_power(1.0 + z, 0).coeff(5) == 0);

template <typename F> bool rejects(F f) {
  try {
    f();
  } catch (std::domain_error const &) {
    return true;
  }
  return false;
}

int main() {
  for (double absorbed : {0.001, 0.01, 0.05}) {
    if (std::abs(depth(absorbed) + std::log1p(-absorbed)) > 3e-9 ||
        std::abs(half_path(absorbed) - std::sqrt(1 - absorbed)) > 1e-9 ||
        std::abs(transmitted(absorbed) - (1 - absorbed)) > 1e-15)
      return 1;
  }
  return !(rejects([] { (void)p::series_exp(1.0 + z); }) &&
           rejects([] { (void)p::series_log(z); }) &&
           rejects([] { (void)p::series_power(z, .5); }) && rejects([] {
             (void)p::series_power(1.0 + z,
                                   std::numeric_limits<double>::infinity());
           }));
}
