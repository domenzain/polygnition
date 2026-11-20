#include <polygnition/multipoint.hpp>
#include <array>
#include <cstdint>
#include <complex>
#include <limits>
#include <polygnition/prepared.hpp>

namespace poly = polygnition::polynomial;

template <typename T>
concept has_tree = requires(std::array<T, 2> xs) { poly::prepare_remainder_tree(xs); };
static_assert(!has_tree<double> && !has_tree<std::complex<double>>);
template <typename T>
concept applies_int_tree = requires(poly::polynomial_t<T, 2> p) {
  poly::prepare_remainder_tree(std::array{1, 2})(p);
};
static_assert(!applies_int_tree<float>);

int main() {
  // The most negative signed node has no signed additive inverse.
  constexpr int lowest = std::numeric_limits<int>::min();
  constexpr auto large = poly::prepare_remainder_tree(std::array{lowest, lowest + 1});
  static_assert(large(poly::literal<1, 0>()) == std::array{lowest, lowest + 1});
  // Clustered floating nodes go through the regular prepared Horner evaluator.
  poly::polynomial_t<double, 64> power{};
  power[0] = 1.;
  auto horner = poly::prepare(poly::horner, power);
  for (int i = 0; i < 64; ++i) {
    auto x = 1. + (i - 32) / 2048.;
    if (std::abs(horner(x) - std::pow(static_cast<long double>(x), 64)) > 1e-13L)
      return 2;
  }
  // An uneven tree must preserve input order and allow repeated sample points.
  constexpr auto grid = poly::prepare_remainder_tree(std::array{2, -1, 2, 0, 3});
  constexpr auto p = poly::literal<1, 0, 0, 0, 0, 0, 0, 1>(); // x^7 + 1
  static_assert(grid(p) == std::array{129, 0, 129, 1, 2188});
  static_assert(grid(poly::literal<4>()) == std::array{4, 4, 4, 4, 4});
  constexpr auto one = poly::prepare_remainder_tree(std::array{3});
  static_assert(one(poly::literal<2, 1>()) == std::array{7});
  // Divisions would be invalid in Z/(2^32). Monic remainders still work.
  using U = std::uint32_t;
  auto nodes = std::array<U, 5>{0xffffffff, 9, 6, 1, 17};
  auto values = poly::prepare_remainder_tree(nodes)(poly::literal<U{1}, U{2}, U{3}, U{4}>());
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    U x = nodes[i];
    if (values[i] != x*x*x + 2*x*x + 3*x + 4) return 1;
  }
}
