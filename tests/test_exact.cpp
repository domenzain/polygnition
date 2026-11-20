#include <polygnition/exact.hpp>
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
