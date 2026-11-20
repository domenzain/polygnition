#pragma once
#include "polygnition/arithmetic.hpp"

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace polygnition::polynomial {

namespace exact_detail {
template <class P, class Q>
concept same_domain = detail::extended_polynomial_operand<P> &&
                      detail::extended_polynomial_operand<Q> &&
                      std::same_as<typename P::value_type, typename Q::value_type>;

template <int Capacity, class P> constexpr auto buffer(P const &p) {
  polynomial_t<typename P::value_type, Capacity> result{};
  for (int i = 0; i <= Capacity; ++i)
    result[Capacity - i] = p.coeff(i);
  return result;
}

template <std::signed_integral T> constexpr auto magnitude(T a) {
  using U = std::make_unsigned_t<T>;
  return a < 0 ? static_cast<U>(U{0} - static_cast<U>(a)) : static_cast<U>(a);
}
template <class T> constexpr T product(T a, T b) {
  if constexpr (std::signed_integral<T>) {
    bool negative = (a < 0) != (b < 0);
    auto bound = magnitude(negative ? std::numeric_limits<T>::min()
                                    : std::numeric_limits<T>::max());
    if (b && magnitude(a) > bound / magnitude(b))
      throw std::overflow_error("polynomial coefficient product overflow");
  } else if constexpr (std::unsigned_integral<T>) {
    // Promote narrow operands to an unsigned type before multiplying.
    using U = std::make_unsigned_t<decltype(+a)>;
    return static_cast<T>(static_cast<U>(a) * static_cast<U>(b));
  }
  return a * b;
}

template <class T> constexpr T difference(T a, T b) {
  if constexpr (std::signed_integral<T>) {
    if ((b > 0 && a < std::numeric_limits<T>::min() + b) ||
        (b < 0 && a > std::numeric_limits<T>::max() + b))
      throw std::overflow_error("polynomial coefficient difference overflow");
  }
  return a - b;
}

template <class P> struct division_result {
  typename P::value_type scale{1};
  P quotient{};
  P remainder{};
};

// TAOCP 4.6.1 R2 scales even when the next leading coefficient is zero.
template <class P, class Q>
constexpr auto pseudo_reduce(P const &u, Q const &v) {
  using T = typename P::value_type;
  constexpr int N = P::degree;
  auto r = buffer<N>(u);
  division_result<decltype(r)> out{};
  int n = effective_degree(v);
  if (n < 0) throw std::domain_error("zero polynomial divisor");
  auto lead = v.coeff(n);
  for (int d = effective_degree(r); d >= n; --d) {
    auto k = d - n;
    auto q = r.coeff(d);
    out.scale = product(out.scale, lead);
    for (int j = k + 1; j <= N; ++j)
      out.quotient[N - j] = product(out.quotient.coeff(j), lead);
    out.quotient[N - k] = q;
    r[N - d] = T{};
    for (int j = d - 1; j >= 0; --j) {
      auto &x = r[N - j];
      x = product(x, lead);
      if (j >= k) x = difference(x, product(q, v.coeff(j - k)));
    }
  }
  out.remainder = r;
  return out;
}
} // namespace exact_detail

// TAOCP 4.6.1, Algorithm R, eq. (8): scale*u = quotient*v + remainder.
// Results retain the numerator capacity so padded runtime divisors are valid.
template <class P, class Q> requires exact_detail::same_domain<P, Q>
[[nodiscard]] constexpr auto pseudo_divide(P const &u, Q const &v) {
  return exact_detail::pseudo_reduce(u, v);
}

} // namespace polygnition::polynomial
