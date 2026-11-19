// Regression for GCC 15 SLP when complex scaling and cyclic butterflies
// are optimized together. Keep the intermediate diagnostics observable: a
// simple return-value-only probe does not reproduce the affected codegen.
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <polygnition/cyclic.hpp>

namespace poly = polygnition::polynomial;
std::uint64_t random_bits(std::uint64_t &state) {
  state += 0x9e3779b97f4a7c15ULL;
  auto z = state;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}
double uniform(std::uint64_t &state) {
  return double(random_bits(state) >> 11) / 9007199254740992.0;
}

using C = std::complex<double>;
[[gnu::noinline]] bool inspect(poly::polynomial_t<double, 8> const &p, C x) {
  auto plan = poly::prepare_cyclic_points<2>(C{-1, 0});
  auto values = plan(p, x);
  auto pair = poly::evaluate_opposite_points(p, x);
  auto a = poly::detail::variable_power<2>(x);
  auto rem = poly::remainder_binomial<2>(p, a);
  auto even = poly::detail::evaluate_residue<2, 0>(p, a);
  auto odd = poly::detail::evaluate_residue<2, 1>(p, a);
  auto ev =
      poly::evaluate(poly::horner, poly::residue_coefficients<2, 0>(p), a);
  auto od =
      poly::evaluate(poly::horner, poly::residue_coefficients<2, 1>(p), a);
  auto direct = poly::evaluate(poly::horner, p, x);
  std::cout << std::setprecision(17) << "x=" << x << " a=" << a << "\n";
  std::cout << "cycle=" << values[0] << " pair=" << pair.first
            << " direct=" << direct << "\n";
  std::cout << "rem=" << rem.coeff(0) << "," << rem.coeff(1) << "\n";
  std::cout << "residue=" << even << "," << odd << " separate=" << ev << ","
            << od << "\n";
  std::cout << "reconstruct=" << even + x * odd
            << " remreconstruct=" << rem.coeff(0) + x * rem.coeff(1) << "\n";
  for (auto c : p)
    std::cout << c << ",";
  std::cout << "\n";
  return std::abs(values[0] - direct) < 1e-13 &&
         std::abs(values[1] - pair.second) < 1e-13;
}
int main(int argc, char **argv) {
  std::uint64_t state = 5573589319906701683ULL ^ (8ULL << 17);
  if (argc > 1)
    state = std::strtoull(argv[1], nullptr, 10);
  poly::polynomial_t<double, 8> p{};
  for (auto &c : p)
    c = uniform(state) - 0.5;
  auto angle = 2 * std::numbers::pi * uniform(state);
  auto radius = 0.25 + 0.65 * uniform(state);
  return inspect(p, C{radius * std::cos(angle), radius * std::sin(angle)}) ? 0
                                                                           : 1;
}
