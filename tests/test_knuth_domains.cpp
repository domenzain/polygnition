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
} // namespace

int main() {
}
