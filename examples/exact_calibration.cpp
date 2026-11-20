#include <polygnition/factor.hpp>
#include <iostream>

namespace poly = polygnition::polynomial;

int main() {
  // An analog sensor model has the transfer function
  // 2(s+1)(s+2) / ((s+1)(s+3)). Calibrated integer coefficients retain
  // the exact common factor, even though it is padded to the workspace degree.
  constexpr auto numerator = poly::literal<2, 6, 4>();
  constexpr auto denominator = poly::literal<1, 4, 3>();
  constexpr auto common = poly::exact_gcd(numerator, denominator);
  constexpr auto reduced_num = poly::pseudo_divide(numerator, common);
  constexpr auto reduced_den = poly::pseudo_divide(denominator, common);
  static_assert(reduced_num.scale == 1 && reduced_den.scale == 1);
  static_assert(poly::same_polynomial(reduced_num.quotient, poly::literal<2, 4>()) &&
                poly::same_polynomial(reduced_den.quotient, poly::literal<1, 3>()));
  std::cout << "Reduced sensor transfer function: (2s + 4) / (s + 3)\n";

  // The fitted error against a pressure threshold has one crossing at -1
  // and a tangency at 2 in scaled pressure coordinates. A sign-change scan
  // of the error alone misses the tangency.
  constexpr auto error = poly::literal<1, -3, 0, 4>();
  constexpr int contacts = poly::sturm_count(error, -2, 3);
  static_assert(contacts == 2);
  constexpr auto factors = poly::factor_integer(error);
  std::cout << "Threshold contacts in (-2, 3]: " << contacts << '\n';
  for (std::size_t i = 0; i < factors.size; ++i) {
    auto const &factor = factors.factors[i];
    std::cout << "  scaled pressure " << -factor.polynomial.coeff(0)
              << ", multiplicity " << factor.multiplicity << '\n';
  }
}
