#include <cstdint>
#include <limits>
#include <polygnition/geometric_sum.hpp>
#include <polygnition/modulo.hpp>
#include <stdexcept>

namespace p = polygnition::polynomial;

template <typename M>
concept valid_modulus = requires(M m) { p::modulo(m); };
template <typename A, typename B>
concept can_multiply = requires(A a, B b) { a * b; };

constexpr auto fib = p::modulo(p::literal<1, -1, -1>());
constexpr auto wrap = p::modulo(p::literal<1, 0, 0, -1>());
static_assert(!valid_modulus<decltype(p::literal<2, 1>())>);
static_assert(!valid_modulus<decltype(p::literal<1>())>);
static_assert(!can_multiply<decltype(fib), decltype(wrap)>);
static_assert(p::literal<1, -1, -1>()(fib) == 0);
static_assert(p::power(fib, 8) == 21 * fib + 13);
static_assert(p::power(fib, 0u) == 1);
static_assert(p::geometric_sum<5>(fib) == 7 * fib + 5);
static_assert(p::power(wrap, 17) == wrap * wrap);
static_assert(p::modulo(p::literal<1, -7>()) == 7);
static_assert(p::power(p::modulo(p::literal<1u, 0u, 1u>()), 2) + 1u == 0u);
using small = std::uint16_t;
constexpr auto narrow =
    p::modulo(p::literal<small{1}, small{0}, small{65535}>());
static_assert(p::power(narrow, 2) == small{1});
static_assert((small{65535} * narrow) * (small{65535} * narrow) == 1);
static_assert(small{65535} * narrow + narrow == 0);
static_assert(-narrow == small{65535} * narrow);
constexpr auto narrow_fib =
    p::modulo(p::literal<small{1}, small{65535}, small{65535}>());
static_assert(narrow_fib * narrow_fib - narrow_fib == 1);
static_assert(p::geometric_sum<3>(narrow) == 2 + narrow);
static_assert(sizeof(fib) == 2 * sizeof(int));
// Multiplying a linear term by the identity needs no reduction coefficient.
constexpr auto large_relation =
    p::modulo(p::literal<1, 0, std::numeric_limits<int>::min()>());
static_assert(p::power(large_relation, 1) == large_relation);

int main() {
  auto const u = p::modulo(p::literal<1., -1.2, 1.>());
  auto last = 1.0, next = 1.2;
  for (unsigned n = 0; n < 80; ++n) {
    auto const weights = p::power(u, n);
    if (std::abs(weights.coeff(0) + 1.2 * weights.coeff(1) - last) > 1e-12)
      return 1;
    auto value = 1.2 * next - last;
    last = next;
    next = value;
  }
  try {
    (void)p::modulo(p::literal<1, std::numeric_limits<int>::min()>());
    return 1;
  } catch (std::overflow_error const &) {}
  try {
    (void)p::power(u, -1);
  } catch (std::domain_error const &) {
    return 0;
  }
  return 1;
}
