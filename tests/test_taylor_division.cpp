#include <boost/ut.hpp>
#include <complex>
#include <limits>
#include <polygnition/taylor.hpp>

namespace poly = polygnition::polynomial;
namespace ut = boost::ut;

// A finite transfer function determines any requested impulse prefix, even
// when the denominator itself has only two delay coefficients.
constexpr auto impulse =
    poly::series_quotient<12>(0.25, poly::literal<-.75, 1.>());
static_assert(impulse.coeff(3) == 27. / 256 &&
              impulse.coeff(12) == 531441. / 67108864);
template <typename A, typename B>
concept can_expand_to_three =
    requires(A a, B b) { poly::series_quotient<3>(a, b); };
static_assert(
    !can_expand_to_three<poly::dual<double>, decltype(poly::literal<1, 1>())>);
static_assert(!can_expand_to_three<double, poly::dual<double>>);

using S = poly::taylor_series<double, 3>;
constexpr S linear{0, 0, 1, 2};
// 1 / (2+t) = 1/2 - t/4 + t²/8 - t³/16 + O(t⁴).
constexpr auto reciprocal = 1 / linear;
static_assert(reciprocal == S{-0.0625, 0.125, -0.25, 0.5});
constexpr poly::dual<float> numerator{2, 3};
constexpr auto mixed = numerator / linear;
static_assert(std::same_as<decltype(mixed), poly::dual<double> const>);
static_assert(mixed == poly::dual<double>{0.25, 1.5});
static_assert((linear / numerator).derivative<1>() < -0.111 &&
              (linear / numerator).derivative<1>() > -0.112);
constexpr poly::taylor_series<double, 0> constant{2};
static_assert((linear / constant).derivative<0>() == 1.0);
static_assert(
    std::same_as<decltype(linear / constant), poly::taylor_series<double, 0>>);
int main() {
  ut::test("singular_taylor_divisors") = [] {
    ut::expect(ut::throws<std::domain_error>(
        [] { (void)(1.0 / poly::dual<double>{1, 0}); }));
    ut::expect(ut::throws<std::domain_error>([] { (void)(linear / 0.0); }));
  };

  ut::test("tiny_real_constant_divides_without_forming_its_reciprocal") = [] {
    constexpr double tiny = std::numeric_limits<double>::denorm_min();
    ut::expect((poly::dual<double>{0, tiny} / tiny).derivative<0>() == 1);
  };

  ut::test("complex_taylor_reciprocal") = [] {
    using C = std::complex<double>;
    poly::dual<C> const denominator{C{1, 0}, C{0, 1}};
    auto const q = 1.0 / denominator;
    ut::expect(q.derivative<0>() == C{0, -1});
    ut::expect(q.derivative<1>() == C{1, 0});
  };
}
