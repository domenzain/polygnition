#include <array>
#include <boost/ut.hpp>
#include <cmath>
#include <complex>
#include <polygnition/taylor.hpp>
#include <span>

namespace poly = polygnition::polynomial;
namespace ut = boost::ut;
using complex_t = std::complex<double>;

namespace {
constexpr auto linear = poly::polynomial_t{1e-200, 2e-200};
constexpr auto linear_value = poly::evaluate(
    poly::knuth, linear, polygnition::split_complex<double>{1e308, -1e308});
static_assert(linear_value.real == 1e108 && linear_value.imag == -1e108);
constexpr auto quadratic = poly::polynomial_t{1e-308, -2e-154, 3e-308};
constexpr auto large = polygnition::split_complex<double>{1e154, 1e154};
constexpr auto quadratic_value = poly::evaluate(poly::knuth, quadratic, large);
static_assert(quadratic_value.real < -1.99 && quadratic_value.real > -2.01);
static_assert(!poly::evaluatable<poly::algorithm::knuth_unit_circle_t,
                                 decltype(quadratic), poly::dual<complex_t>>);

template <int Degree> auto unit_values_match_reference() -> bool {
  poly::polynomial_t<double, Degree> p{};
  for (int i = 0; i <= Degree; ++i)
    p[i] = ((i * 7) % 11 - 5) / 16.0;
  for (int sample = 0; sample < 256; ++sample) {
    double const angle = sample / 256.0 * 2.0 * std::acos(-1.0);
    auto const z = complex_t{std::cos(angle), std::sin(angle)};
    auto const wide = std::complex<long double>{z.real(), z.imag()};
    auto reference = std::complex<long double>{};
    for (double c : p)
      reference = reference * wide + static_cast<long double>(c);
    auto const value = poly::evaluate(poly::knuth_unit_circle, p, z);
    // sin/cos points have a rounded norm: this includes the small input-domain
    // error as well as recurrence rounding, with a scale for cancellation.
    if (std::abs(std::complex<long double>{value} - reference) >
        1e-10L * (1.0L + std::abs(reference)))
      return false;
  }
  return true;
}
} // namespace

int main() {
  ut::test("unit_circle_matches_independent_complex_arithmetic") = [] {
    ut::expect(
        unit_values_match_reference<0>() && unit_values_match_reference<1>() &&
        unit_values_match_reference<2>() && unit_values_match_reference<7>() &&
        unit_values_match_reference<32>() &&
        unit_values_match_reference<128>());
  };

}
