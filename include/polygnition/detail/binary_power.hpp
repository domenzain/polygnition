#pragma once

namespace polygnition::polynomial::detail {
// TAOCP vol. 2, §4.6.3, Algorithm A. The caller supplies the product and
// the initial accumulator, so each multiplication stays in its own domain.
template <typename Initial, typename T, typename Integer, typename Product>
constexpr T binary_power(Initial initial, T base, Integer n, Product multiply) {
  T result(initial);
  while (n != 0) {
    if (n % 2) result = multiply(result, base);
    n /= 2;
    if (n != 0) base = multiply(base, base);
  }
  return result;
}
} // namespace polygnition::polynomial::detail
