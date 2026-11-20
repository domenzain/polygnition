#include <polygnition/hensel.hpp>
#include <limits>
#include <bit>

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

constexpr auto all_linear = poly::polynomial_t{F{1}, F{}, F{}, F{}, F{-1}};
constexpr auto split = poly::factor_mod_prime(all_linear);
static_assert(split.size == 4);
constexpr auto irreducible = poly::polynomial_t{F{1}, F{}, F{2}};
static_assert(poly::factor_mod_prime(irreducible).size == 1);

// Independent bit-polynomial arithmetic over F2 checks reconstruction and
// irreducibility for every nonzero polynomial below degree eight.
constexpr unsigned multiply_bits(unsigned a, unsigned b) {
  unsigned result{};
  while (b != 0) {
    if (b & 1U) result ^= a;
    a <<= 1;
    b >>= 1;
  }
  return result;
}
constexpr unsigned reduce_bits(unsigned a, unsigned b) {
  while (std::bit_width(a) >= std::bit_width(b))
    a ^= b << (std::bit_width(a) - std::bit_width(b));
  return a;
}
bool verify_binary_factors() {
  using G = poly::prime_field<2>;
  for (unsigned bits = 1; bits < 256; ++bits) {
    poly::polynomial_t<G, 7> p{};
    for (int i = 0; i < 8; ++i) p[7-i] = G{(bits >> i) & 1U};
    auto f = poly::factor_mod_prime(p);
    unsigned product = f.scalar.residue();
    for (std::size_t j = 0; j < f.size; ++j) {
      unsigned factor{};
      for (auto c : f.factors[j].polynomial) factor = 2 * factor + c.residue();
      if (factor < 2) return false;
      for (unsigned t = 2; 2 * (std::bit_width(t) - 1) <= std::bit_width(factor) - 1; ++t)
        if (reduce_bits(factor, t) == 0) return false;
      for (int k = 0; k < f.factors[j].multiplicity; ++k)
        product = multiply_bits(product, factor);
    }
    if (product != bits) return false;
  }
  return true;
}
constexpr auto biquadratic = poly::polynomial_t{6, 2, 5, 1, 1};
constexpr auto zsplit = poly::factor_integer(biquadratic); // (2x²+1)(3x²+x+1)
static_assert(zsplit.size == 2 && zsplit.scalar == 1);
static_assert(poly::same_polynomial(zsplit.factors[0].polynomial * zsplit.factors[1].polynomial,
                                    biquadratic));
constexpr auto negative = poly::factor_integer(poly::polynomial_t{-4, 4, -1} * -3);
static_assert(negative.size == 1 && negative.scalar == 3 && negative.factors[0].multiplicity == 2);
static_assert(poly::factor_integer(poly::polynomial_t{2, 0, -1}).size == 1);

constexpr auto knuth_u = poly::polynomial_t{1LL, 0LL, 1LL, 0LL, -3LL, -3LL, 8LL, 2LL, -5LL};
constexpr auto knuth_v = poly::polynomial_t{3LL, 0LL, 5LL, 0LL, -4LL, -9LL, 21LL};
static_assert(poly::same_polynomial(poly::exact_gcd<poly::integer_gcd::subresultant>(knuth_v, knuth_u),
                                    poly::polynomial_t{1LL}));
static_assert(poly::same_polynomial(poly::exact_gcd<poly::integer_gcd::subresultant>(u, zero), u));

constexpr auto narrow = poly::polynomial_t<signed char, 4>{6, 2, 5, 1, 1};
static_assert(poly::factor_integer(narrow).size == 2);

constexpr auto section1 = poly::literal<2, 1, 31>();
constexpr auto section2 = poly::literal<3, 2, 41>();
constexpr auto cascade = section1 * section2;
constexpr auto lifted = poly::factor_integer_modular<5>(cascade);
static_assert(lifted.size == 2 && lifted.scalar == 1);
static_assert(poly::same_polynomial(lifted.factors[0].polynomial * lifted.factors[1].polynomial, cascade));
static_assert(poly::factor_integer_modular<2>(cascade).size == 2); // bad leading coefficient
static_assert(poly::factor_integer_modular<5>(poly::polynomial_t{1, 0, -25}).size == 2); // bad discriminant

constexpr auto paired = poly::literal<1, 1, 5>() * poly::literal<1, 0, 1>();
constexpr auto recombined = poly::factor_integer_modular<5>(paired);
static_assert(recombined.size == 2 &&
              poly::same_polynomial(recombined.factors[0].polynomial * recombined.factors[1].polynomial, paired));
constexpr auto mixed = poly::factor_integer_modular<5>(section1 * section1 * section2 * poly::constant<-2>);
static_assert(mixed.scalar == -2 && mixed.size == 2);
static_assert((poly::same_polynomial(mixed.factors[0].polynomial, section1) &&
               mixed.factors[0].multiplicity == 2 && mixed.factors[1].multiplicity == 1) ||
              (poly::same_polynomial(mixed.factors[1].polynomial, section1) &&
               mixed.factors[1].multiplicity == 2 && mixed.factors[0].multiplicity == 1));
constexpr auto max_word = std::numeric_limits<std::uintmax_t>::max();
static_assert(poly::exact_detail::times_mod(max_word - 1, max_word - 1, max_word) == 1);

bool verify_filter_sections() {
  for (int i = 0; i < 21; ++i) {
    auto a = poly::polynomial_t<long long, 2>{2, 1, 31 + 5 * (i % 3)};
    auto b = poly::polynomial_t<long long, 2>{3, 2, 41 + 5 * (i % 7)};
    auto valid = [&](auto const &f) {
      if (f.size != 2 || f.scalar != 1) return false;
      auto const &x = f.factors[0], &y = f.factors[1];
      return x.multiplicity == 1 && y.multiplicity == 1 &&
             ((poly::same_polynomial(x.polynomial, a) && poly::same_polynomial(y.polynomial, b)) ||
              (poly::same_polynomial(x.polynomial, b) && poly::same_polynomial(y.polynomial, a)));
    };
    if (!valid(poly::factor_integer_modular<5>(a * b)) || !valid(poly::factor_integer(a * b)))
      return false;
  }
  return true;
}

constexpr auto large_prs_case = poly::literal<2LL, 1LL, 31LL>() * poly::literal<3LL, 2LL, 66LL>();

// These squarefree quintics lose degree or pick up repeated factors modulo
// the first prime. The direct signed-integer derivative GCD can overflow.
bool handles_bad_squarefree_primes() {
  using quintic = poly::polynomial_t<long long, 5>;
  using small_factor = poly::polynomial_t<long long, 2>;
  auto verify = [](quintic p, long long scalar, std::array<small_factor, 3> expected) {
    for (auto const &r : {poly::factor_integer(p), poly::factor_integer_modular<3>(p),
                          poly::factor_integer_modular<5>(p), poly::factor_integer_modular<7>(p)}) {
      if (r.size != expected.size() || r.scalar != scalar) return false;
      for (auto const &e : expected) {
        if (std::none_of(r.factors.begin(), r.factors.begin() + r.size, [&](auto const &f) {
              return f.multiplicity == 1 && poly::same_polynomial(f.polynomial, e);
            })) return false;
      }
    }
    return true;
  };
  // Each primitive quadratic below has negative discriminant.
  return verify({-12, 44, -42, 52, 0, 18}, -2, {{{0, 1, -3}, {3, 1, 1}, {2, -2, 3}}}) &&
         verify({-6, -11, -19, -1, -5, 6}, -1, {{{0, 2, -1}, {3, 1, 2}, {1, 2, 3}}});
}

int main() {
  if (poly::factor_integer(large_prs_case).size != 2) return 1;

  if (!handles_bad_squarefree_primes() || !verify_binary_factors() || !verify_filter_sections()) return 1;
  for (int a = -3; a <= 3; ++a) {
    for (int b = -3; b <= 3; ++b) {
      auto dividend = poly::polynomial_t{a, b, a + b};
      auto divisor = poly::polynomial_t{0, b, 1};
      auto scaled = poly::polynomial_t{2, -1} * dividend;
      auto scaled_v = poly::polynomial_t{2, -1} * divisor;
      auto expected = poly::exact_gcd(scaled, scaled_v);
      if (!poly::same_polynomial(poly::exact_gcd<poly::integer_gcd::subresultant>(scaled, scaled_v),
                                 expected)) return 1;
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
