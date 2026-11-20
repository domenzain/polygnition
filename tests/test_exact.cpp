#include <polygnition/prime_field.hpp>
#include <limits>

namespace poly = polygnition::polynomial;

constexpr auto u = poly::polynomial_t{1, 0, -1};
constexpr auto v = poly::polynomial_t{2, 1};
constexpr auto qr = poly::pseudo_divide(u, v);
static_assert(qr.scale == 4 && qr.quotient.coeff(1) == 2 &&
              qr.quotient.coeff(0) == -1 && qr.remainder.coeff(0) == -3);
static_assert(poly::same_polynomial(poly::exact_gcd(poly::literal<0, -4, -4>(),
                                                    poly::polynomial_t{6, 6}),
                                    poly::polynomial_t{2, 2}));
constexpr auto zero = poly::polynomial_t{0};
static_assert(poly::effective_degree(poly::exact_gcd(zero, zero)) == -1);
static_assert(poly::same_polynomial(poly::exact_gcd(u, zero), u));

constexpr auto repeated = poly::polynomial_t{1, -3, 0, 4}; // (x-2)^2(x+1)
constexpr auto factors = poly::squarefree_decompose(repeated);
static_assert(factors.scalar == 1 && factors.size == 2);
static_assert(factors.factors[1].multiplicity == 2);
static_assert(poly::sturm_count(repeated, -1, 2) == 1);
static_assert(poly::sturm_count(repeated, -2, 2) == 2);
static_assert(poly::sturm_count(repeated, 2, 3) == 0);
static_assert(poly::sturm_count(poly::literal<-2, 0, 2, -3>(), -10, 10) == 1);

using F = poly::prime_field<5>;
static_assert(F{3} / F{2} == F{4});
constexpr auto repeated_mod5 = poly::polynomial_t{F{1}, F{}, F{}, F{}, F{}, F{-1}};
constexpr auto pparts = poly::squarefree_decompose(repeated_mod5);
static_assert(pparts.size == 1 && pparts.factors[0].multiplicity == 5 &&
              pparts.factors[0].polynomial.coeff(0) == F{-1});
static_assert(poly::exact_gcd(repeated_mod5, poly::polynomial_t{F{2}, F{-2}}).coeff(1) == F{1});

int main() {
  for (int a = -3; a <= 3; ++a) {
    for (int b = -3; b <= 3; ++b) {
      auto dividend = poly::polynomial_t{a, b, a + b};
      auto divisor = poly::polynomial_t{0, b, 1};
      auto result = poly::pseudo_divide(dividend, divisor);
      if (!poly::same_polynomial(result.scale * dividend,
                                 result.quotient * divisor + result.remainder) ||
          poly::effective_degree(result.remainder) >= poly::effective_degree(divisor))
        return 1;
    }
  }
  try {
    (void)poly::pseudo_divide(u, zero);
    return 1;
  } catch (std::domain_error const &) {}
  try {
    (void)poly::pseudo_divide(u, poly::polynomial_t{std::numeric_limits<int>::max(), 1});
    return 1;
  } catch (std::overflow_error const &) {}
}
