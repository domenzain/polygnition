#include <polygnition/hensel.hpp>

#include <array>
#include <chrono>
#include <cstdio>

namespace poly = polygnition::polynomial;
using integer = long long;
using clock_type = std::chrono::steady_clock;

template <class Run> void measure(char const *name, int repetitions, Run run) {
  auto start = clock_type::now();
  unsigned long long checksum = 0;
  for (int i = 0; i < repetitions; ++i) checksum += static_cast<unsigned long long>(run(i));
  auto elapsed = std::chrono::duration<double, std::nano>(clock_type::now() - start).count();
  std::printf("%-24s %10.1f ns/call  %llu\n", name, elapsed / repetitions, checksum);
}

template <poly::integer_gcd M> void measure_gcd(char const *name) {
  measure(name, 12000, [](int i) {
    // Vary the two low coefficients independently across 63 operand pairs.
    auto a = poly::polynomial_t<integer, 6>{1, 0, -3, 0, 2, i % 9 - 4, 1};
    auto b = poly::polynomial_t<integer, 5>{1, 1, 0, -2, i % 7 - 3, -1};
    auto g = poly::exact_gcd<M>(a, b);
    return g.coeff(0) + g.coeff(1);
  });
}

template <poly::integer_gcd M> void measure_knuth(char const *name) {
  measure(name, 12000, [](int i) {
    // TAOCP 4.6.1 eq. (9), reflected in x and scaled by small integer contents.
    integer s = (i % 2 == 0) ? 1 : -1;
    auto a = poly::polynomial_t<integer, 8>{1, 0, 1, 0, -3, -3*s, 8, 2*s, -5};
    auto b = poly::polynomial_t<integer, 6>{3, 0, 5, 0, -4, -9*s, 21};
    auto g = poly::exact_gcd<M>(a * static_cast<integer>(i % 5 + 1),
                               b * static_cast<integer>(i % 7 + 1));
    return g.coeff(0);
  });
}

int main() {
  measure_knuth<poly::integer_gcd::primitive>("primitive Knuth (8,6)");
  measure_knuth<poly::integer_gcd::subresultant>("subresultant Knuth (8,6)");
  measure_gcd<poly::integer_gcd::primitive>("primitive gcd (6,5)");
  measure_gcd<poly::integer_gcd::subresultant>("subresultant gcd (6,5)");
  measure("pseudo-divide (6,2)", 30000, [](int i) {
    auto p = poly::polynomial_t<integer, 6>{1, 3, i % 13 - 6, 2, 0, -4, 1};
    auto q = poly::polynomial_t<integer, 2>{2, i % 7 - 3, -1};
    return poly::pseudo_divide(p, q).remainder.coeff(0);
  });
  measure("Sturm quartic", 5000, [](int i) {
    auto f = poly::polynomial_t<integer, 4>{1, 0, -5, i % 5 - 2, 4};
    return poly::sturm_count(f, -2, i % 3);
  });
  measure("Berlekamp F5 quartic", 1200, [](int i) {
    using F = poly::prime_field<5>;
    auto f = poly::polynomial_t<F, 4>{1, 0, i % 4, 0, -1};
    return poly::factor_mod_prime(f).size;
  });
  auto cascade = [](int i) {
    // Cascading two damped second-order filter sections multiplies denominators.
    auto a = poly::polynomial_t<integer, 2>{2, 1, 31 + 5 * (i % 3)};
    auto b = poly::polynomial_t<integer, 2>{3, 2, 41 + 5 * (i % 7)};
    return a * b;
  };
  measure("Kronecker filter stages", 180, [&](int i) {
    return poly::factor_integer(cascade(i)).size;
  });
  measure("Hensel filter stages", 180, [&](int i) {
    return poly::factor_integer_modular<5>(cascade(i)).size;
  });
  measure("integer quartic", 1000, [](int i) {
    auto a = poly::polynomial_t<integer, 2>{1, i % 5 - 2, 2};
    auto b = poly::polynomial_t<integer, 2>{2, i % 3 - 1, 1};
    return poly::factor_integer(a * b).size;
  });
}
