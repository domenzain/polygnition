#include <boost/ut.hpp>
#include <array>
#include <complex>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <polygnition/dev/helpers.hpp>
#include <polygnition/poly.hpp>

namespace poly = polygnition::polynomial;
namespace dev = polygnition::dev;
namespace ut = boost::ut;

int main() {
  ut::test("horner_int") = [] {
    // p(x) = 1·x³ + 2·x² + 3·x + 4
    // coefficients c₃..c₀ = {1,2,3,4}
    constexpr auto N = 3;
    auto const p = dev::iota_poly<int, N>(); // {1,2,3,4} ≡ c₃..c₀
    auto const x = 5;
    auto const x2 = x * x;  // x²
    auto const x3 = x2 * x; // x³
    auto const expected = 1 * x3 + 2 * x2 + 3 * x + 4;
    auto const got = p(x);
    ut::expect(got == expected);
  };

  ut::test("horner_double") = [] {
    // p(x) = 1·x⁵ + 2·x⁴ + 3·x³ + 4·x² + 5·x + 6
    // coefficients c₅..c₀ = {1,2,3,4,5,6}
    constexpr auto N = 5;
    auto const p = dev::iota_poly<double, N>(); // {1,2,3,4,5,6} ≡ c₅..c₀
    auto const x = 1.25;
    auto const x2 = x * x;  // x²
    auto const x3 = x2 * x; // x³
    auto const x4 = x3 * x; // x⁴
    auto const x5 = x4 * x; // x⁵
    auto const expected =
        1.0 * x5 + 2.0 * x4 + 3.0 * x3 + 4.0 * x2 + 5.0 * x + 6.0;
    auto const got = p(x);
    ut::expect(ut::approx(got, expected, 1e-12));
  };

  ut::test("horner_uint32_modular_degree4") = [] {
    constexpr auto N = 4;
    auto const p = poly::polynomial_t<uint32_t, N>{
        0xFFFFFFF0u, 0xABCDEF01u, 0x12345678u, 0x9ABCDEF0u, 0x1u};
    auto const x = 0xFFFFFFFEu;
    constexpr auto mod = uint64_t{1} << 32;
    auto const x64 = static_cast<uint64_t>(x);
    auto const expected = static_cast<uint32_t>(
        (((((uint64_t{0} * x64 + p[0]) * x64 + p[1]) * x64 + p[2]) * x64 +
          p[3]) *
             x64 +
         p[4]) %
        mod);
    auto const got = p(x);
    ut::expect(got == expected);
  };

}
