#include <algorithm>
#include <boost/ut.hpp>
#include <polygnition/poly.hpp>
#include <type_traits>

namespace poly = polygnition::polynomial;
namespace ut = boost::ut;

template <typename P>
concept coefficient_assignable = requires(P p) {
  p[std::size_t{}] = typename P::value_type{};
};

// make sure it remains lightweight
static_assert(std::is_aggregate_v<poly::polynomial_t<double, 0>>);
static_assert(coefficient_assignable<poly::polynomial_t<double, 2>>);

int main() {
  ut::test("construction") = [] {
    auto const p = poly::polynomial_t{1., 2, 3};
    static_assert(std::is_same_v<typename decltype(p)::value_type, double>);
    ut::expect(poly::degree(p) == 2);
    ut::expect(p[0] == 1.);
  };

  ut::test("default_construction") = [] {
    ut::expect(std::ranges::all_of(
        poly::polynomial_t<double, 3>{},
        [](auto coefficient) { return coefficient == 0.0; }));
  };
}
