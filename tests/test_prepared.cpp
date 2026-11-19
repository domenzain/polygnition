#include <array>
#include <boost/ut.hpp>
#include <polygnition/prepared.hpp>

namespace poly = polygnition::polynomial;
namespace ut = boost::ut;

namespace {
using quadratic = poly::polynomial_t<double, 2>;
using quartic = poly::polynomial_t<double, 4>;
using quintic = poly::polynomial_t<double, 5>;
template <typename P>
concept can_borrow_temporary = requires { poly::borrow(poly::horner, P{}); };

static_assert(!can_borrow_temporary<quadratic>);
constexpr auto static_quadratic = poly::literal<1.0, -2.0, 3.0>();
constexpr auto static_bound = poly::bind(poly::automatic, static_quadratic);
static_assert(sizeof(static_bound) == 1);
} // namespace

int main() {
  ut::test("storage is independent of evaluator semantics") = [] {
    auto p = quadratic{1.0, -2.0, 3.0};
    auto const owned = poly::bind(poly::horner, p);
    auto const view = poly::borrow(poly::horner, p);
    auto const before = p(0.25);

    static_assert(sizeof(owned) == sizeof(p));
    static_assert(sizeof(view) == sizeof(decltype(&p)));

    p.coeff<0>() = 7.0;
    ut::expect(owned(0.25) == before);
    ut::expect(view(0.25) == p(0.25));
  };

}
