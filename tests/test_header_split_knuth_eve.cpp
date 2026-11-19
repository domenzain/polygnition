#include <boost/ut.hpp>
#include <array>
#include <polygnition/knuth_eve.hpp>

namespace poly = polygnition::polynomial;
namespace ut = boost::ut;

extern "C" double polygnition_poly_only_knuth_eve_eval(double x);

int main() {
  ut::test("poly-only TU and knuth_eve TU agree on explicit evaluation") = [] {
    constexpr auto p = poly::literal<2.0, 3.0, 4.0, -7.0, -70.0, -29.0>();
    constexpr auto pre = poly::preprocess_knuth_eve(p, std::array{5.0, -7.0});
    auto const x = 0.75;
    ut::expect(ut::approx(polygnition_poly_only_knuth_eve_eval(x),
                          poly::evaluate(poly::knuth_eve, pre, x), 1e-12));
  };
}
