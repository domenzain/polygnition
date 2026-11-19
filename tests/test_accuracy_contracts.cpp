#include <boost/ut.hpp>
#include <cfenv>
#include <complex>
#include <limits>
#include <polygnition/poly.hpp>

namespace poly = polygnition::polynomial;
namespace ut = boost::ut;

int main() {
  ut::test("degree-zero evaluators project coefficients") = [] {
    auto const p = poly::polynomial_t<double, 0>{7.0};
    auto const unused = std::numeric_limits<double>::signaling_NaN();
    auto const check_real = [&]<typename Algorithm>(Algorithm algorithm) {
      std::feclearexcept(FE_ALL_EXCEPT);
      ut::expect(poly::evaluate(algorithm, p, unused) == 7.0);
      ut::expect((std::fetestexcept(FE_INVALID) & FE_INVALID) == 0);
    };

    check_real(poly::horner);
    check_real(poly::estrin);
    check_real(poly::dorn<2>);

    std::feclearexcept(FE_ALL_EXCEPT);
    auto const got = poly::evaluate(
        poly::knuth, p, std::complex<double>{unused, unused});
    ut::expect(got == std::complex<double>{7.0, 0.0});
    ut::expect((std::fetestexcept(FE_INVALID) & FE_INVALID) == 0);
  };
}
