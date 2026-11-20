#include <polygnition/hensel.hpp>
#include <iostream>

namespace poly = polygnition::polynomial;
using polynomial = poly::polynomial_t<long long, 4>;

int main() {
  int left, right;
  while (std::cin >> left >> right) {
    polynomial a{}, b{};
    for (auto &c : a) std::cin >> c;
    for (auto &c : b) std::cin >> c;
    if (!std::cin) return 1;

    auto gcd = poly::exact_gcd(a, b);
    if (poly::exact_gcd<poly::integer_gcd::subresultant>(a, b) != gcd) {
      std::cerr << "GCD strategies disagree\n";
      return 1;
    }
    for (auto c : gcd) std::cout << c << ' ';
    if (poly::effective_degree(a) < 0) {
      std::cout << "-1 0 0\n";
      continue;
    }
    auto count = poly::sturm_count(a, left, right);
    auto kronecker = poly::factor_integer(a);
    auto hensel = poly::factor_integer_modular<5>(a);
    if (kronecker.scalar != hensel.scalar || kronecker.size != hensel.size)
      return 1;
    std::cout << count << ' ' << kronecker.scalar << ' ' << kronecker.size;
    for (std::size_t i = 0; i < kronecker.size; ++i) {
      auto const &k = kronecker.factors[i];
      bool found = false;
      for (std::size_t j = 0; j < hensel.size; ++j) {
        auto const &h = hensel.factors[j];
        if (k.polynomial == h.polynomial && k.multiplicity == h.multiplicity)
          found = true;
      }
      if (!found) {
        std::cerr << "Integer factorization strategies disagree\n";
        return 1;
      }
      std::cout << ' ' << k.multiplicity;
      for (auto c : k.polynomial) std::cout << ' ' << c;
    }
    std::cout << '\n';
  }
}
