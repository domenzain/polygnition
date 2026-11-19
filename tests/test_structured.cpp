#include <array>
#include <boost/ut.hpp>
#include <cmath>
#include <complex>
#include <limits>
#include <polygnition/prepared.hpp>
#include <polygnition/structured.hpp>
#include <polygnition/taylor.hpp>
#include <type_traits>

namespace poly = polygnition::polynomial;
namespace ut = boost::ut;

namespace {
constexpr auto p = poly::literal<1, 2, 3, 4, 5>();
constexpr auto even = poly::residue_coefficients<2, 0>(p);
constexpr auto odd = poly::residue_coefficients<2, 1>(p);
static_assert(std::is_empty_v<decltype(even)>);
static_assert(even == poly::literal<1, 3, 5>());
static_assert(odd == poly::literal<2, 4>());
static_assert(poly::residue_coefficients<1, 0>(p) == p);
static_assert(poly::residue_coefficients<99, 98>(p) == poly::literal<0>());
static_assert(poly::residue_coefficients<99, 4>(p) == poly::literal<1>());
} // namespace

int main() {
  ut::test("residues_reconstruct_and_retain_owned_preparation") = [] {
    auto source = poly::polynomial_t<double, 8>{1, 2, 3, 4, 5, 6, 7, 8, 9};
    auto const r0 = poly::residue_coefficients<3, 0>(source);
    auto const r1 = poly::residue_coefficients<3, 1>(source);
    auto const r2 = poly::residue_coefficients<3, 2>(source);
    for (double x : {-1.0, -0.5, 0.0, 0.5, 1.0}) {
      auto const cube = x * x * x;
      ut::expect(r0(cube) + x * r1(cube) + x * x * r2(cube) == source(x));
    }
    auto evaluator = [] {
      auto local = poly::polynomial_t<double, 3>{2, 3, 4, 5};
      return poly::prepare(poly::horner,
                           poly::residue_coefficients<2, 1>(local));
    }();
    ut::expect(evaluator(4.0) == 12.0);
  };

}
