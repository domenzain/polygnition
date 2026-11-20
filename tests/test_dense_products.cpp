#include <polygnition/dense_product.hpp>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>

namespace poly = polygnition::polynomial;

int main() {
  // Unequal odd lengths exercise the shifted middle term and leading zeros.
  constexpr auto a = poly::literal<0, 2, -3, 4, 5>();
  constexpr auto b = poly::literal<-2, 0, 1, 3>();
  static_assert(poly::multiply_karatsuba<2>(a, b) ==
                poly::literal<0, -4, 6, -6, -7, -5, 17, 15>());
  static_assert(poly::multiply_karatsuba<2>(a, poly::literal<3>()) == a * 3);
  // Signed half-sums can overflow even when all final coefficients are zero.
  constexpr int top = std::numeric_limits<int>::max();
  static_assert(poly::multiply_karatsuba<1>(poly::literal<top, top>(),
                                           poly::literal<0, 0>()) == poly::literal<0, 0, 0>());
  // Unsigned short multiplication normally promotes to signed int.
  using Narrow = std::uint16_t;
  constexpr poly::polynomial_t<Narrow, 0> max_short{65535};
  static_assert(poly::multiply_karatsuba(max_short, max_short)[0] == 1);
  using U = std::uint32_t;
  poly::polynomial_t<U, 69> u{};
  poly::polynomial_t<U, 63> v{};
  for (std::size_t i = 0; i < u.size(); ++i) u[i] = U{0xf3b07021} * (i + 1);
  for (std::size_t i = 0; i < v.size(); ++i) v[i] = U{0xa9375e07} * (i + 3);
  if (poly::multiply_karatsuba(u, v) != u * v) return 1;
}
