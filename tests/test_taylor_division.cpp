#include <boost/ut.hpp>
#include <complex>
#include <cstdint>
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
// With constant -1, (3 + 2t)/(-1+t) = -3 -5t -5t².
constexpr auto signed_ratio = poly::taylor_series<int, 2>{0, 2, 3} /
                              poly::taylor_series<int, 2>{0, 1, -1};
static_assert(signed_ratio == poly::taylor_series<int, 2>{-5, -5, -3});
// Products and partial sums can exceed the coefficient type before
// cancellation.
template <typename T> constexpr bool signed_quotient_extremes() {
  constexpr T hi = std::numeric_limits<T>::max(),
              lo = std::numeric_limits<T>::min();
  auto linear = poly::dual<T>{hi, 2} / poly::dual<T>{hi, 1};
  auto negated = poly::dual<T>{hi, 1} / poly::dual<T>{1, -1};
  auto sum = poly::taylor_series<T, 2>{lo, T(1 - hi), -1} /
             poly::taylor_series<T, 2>{hi, hi, 1};
  return linear.template coeff<1>() == -hi &&
         negated.template coeff<1>() == lo && sum.template coeff<2>() == lo;
}
static_assert(signed_quotient_extremes<int>() &&
              signed_quotient_extremes<long long>());
// In Z/(2^16), 3 * 43691 = 1 and 3 * 29127 = -43691.
using U = std::uint16_t;
constexpr auto modular = U{1} / poly::taylor_series<U, 1>{U{1}, U{3}};
static_assert(modular.derivative<0>() == 43691 &&
              modular.derivative<1>() == 29127);
static_assert((poly::dual<U>{U{65535}, U{65535}} / U{65535}).derivative<1>() ==
              1);

int main() {
  ut::test("singular_taylor_divisors") = [] {
    ut::expect(ut::throws<std::domain_error>(
        [] { (void)(1.0 / poly::dual<double>{1, 0}); }));
    ut::expect(ut::throws<std::domain_error>([] { (void)(linear / 0.0); }));
  };

  ut::test("nonunits_and_unrepresentable_signed_quotients") = [] {
    ut::expect(ut::throws<std::domain_error>(
        [] { (void)(1 / poly::dual<int>{1, 2}); }));
    ut::expect(ut::throws<std::domain_error>(
        [] { (void)(U{1} / poly::dual<U>{U{1}, U{2}}); }));
    ut::expect(ut::throws<std::overflow_error>([] {
      (void)(poly::dual<int>{0, std::numeric_limits<int>::min()} / -1);
    }));
  };

  ut::test("signed_quotient_outside_storage") = [] {
    constexpr auto hi = std::numeric_limits<long long>::max();
    ut::expect(ut::throws<std::overflow_error>([&] {
      (void)(poly::dual<long long>{0, hi} / poly::dual<long long>{hi, 1});
    }));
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
