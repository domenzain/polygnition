#pragma once
#include "polygnition/arithmetic.hpp"
#include "polygnition/detail/binary_power.hpp"

#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>

namespace polygnition::polynomial {

// Specialize for an exact field whose arithmetic, zero test and division are exact.
template <class T> inline constexpr bool enable_exact_field = false;

namespace exact_detail {
template <class T>
concept gcd_coefficient = std::signed_integral<T> || enable_exact_field<T>;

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
template <std::signed_integral T>
constexpr T from_magnitude(std::make_unsigned_t<T> a, bool negative) {
  if (negative && a == magnitude(std::numeric_limits<T>::min()))
    return std::numeric_limits<T>::min();
  if (a > static_cast<std::make_unsigned_t<T>>(std::numeric_limits<T>::max()))
    throw std::overflow_error("polynomial coefficient overflow");
  return negative ? -static_cast<T>(a) : static_cast<T>(a);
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

template <class T> constexpr T quotient(T a, T b) {
  if (b == T{}) throw std::domain_error("zero coefficient divisor");
  if constexpr (std::signed_integral<T>) {
    if (a == std::numeric_limits<T>::min() && b == T{-1})
      throw std::overflow_error("polynomial coefficient quotient overflow");
    if (a % b != 0) throw std::domain_error("inexact polynomial quotient");
  }
  return a / b;
}

enum class division { ordinary, pseudo, divisibility };
template <class P> struct division_result {
  typename P::value_type scale{1};
  P quotient{};
  P remainder{};
};

// TAOCP 4.6.1 D2 and R2. Algorithm R scales the entire live remainder
// at each elimination, including steps whose leading coefficient is zero.
template <division Mode, bool KeepQuotient, class P, class Q>
constexpr auto reduce(P const &u, Q const &v) {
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
    if constexpr (Mode != division::pseudo) {
      if constexpr (Mode == division::divisibility) {
        // -1 divides every coefficient, including the most negative integer.
        if (lead != T{-1} && q % lead != 0) return std::optional<decltype(r)>{};
      }
      q = quotient(q, lead);
    } else {
      if constexpr (KeepQuotient) {
        out.scale = product(out.scale, lead);
        for (int j = k + 1; j <= N; ++j)
          out.quotient[N - j] = product(out.quotient.coeff(j), lead);
      }
    }
    if constexpr (KeepQuotient) out.quotient[N - k] = q;
    r[N - d] = T{};
    for (int j = d - 1; j >= (Mode == division::pseudo ? 0 : k); --j) {
      auto &x = r[N - j];
      if constexpr (Mode == division::pseudo) x = product(x, lead);
      if (j >= k) x = difference(x, product(q, v.coeff(j - k)));
    }
  }
  if constexpr (Mode == division::divisibility) {
    if (effective_degree(r) >= 0) return std::optional<decltype(r)>{};
    return std::optional{out.quotient};
  } else if constexpr (KeepQuotient) {
    out.remainder = r;
    return out;
  } else {
    return r;
  }
}

template <class P> constexpr auto content(P const &p) {
  using T = typename P::value_type;
  std::make_unsigned_t<T> g{};
  for (T c : p) {
    g = std::gcd(g, magnitude(c));
    if (g == 1) break;
  }
  return g;
}

template <class P> constexpr P normalize(P p, bool positive_leading = true) {
  using T = typename P::value_type;
  auto n = effective_degree(p);
  if (n < 0) return p;
  if constexpr (std::signed_integral<T>) {
    auto g = content(p);
    bool flip = positive_leading && p.coeff(n) < 0;
    if (g == 1 && !flip) return p;
    for (auto &x : p)
      x = from_magnitude<T>(magnitude(x) / g, (x < 0) != flip);
  } else {
    auto lead = p.coeff(n);
    for (auto &x : p) x = quotient(x, lead);
  }
  return p;
}
} // namespace exact_detail

// TAOCP 4.6.1, Algorithm R, eq. (8): scale*u = quotient*v + remainder.
// Results retain the numerator capacity so padded runtime divisors are valid.
template <class P, class Q> requires exact_detail::same_domain<P, Q>
[[nodiscard]] constexpr auto pseudo_divide(P const &u, Q const &v) {
  return exact_detail::reduce<exact_detail::division::pseudo, true>(u, v);
}

enum class integer_gcd { primitive, subresultant };

namespace exact_detail {
template <std::signed_integral T> constexpr T power(T base, int exponent) {
  return detail::binary_power(T{1}, base, exponent, product<T>);
}

// TAOCP 4.6.1, Algorithm C, pp. 428–429. Known powers of preceding
// leading coefficients replace the coefficient GCD after each remainder.
template <class P> constexpr P subresultant(P u, P v) {
  using T = typename P::value_type;
  if (effective_degree(u) < effective_degree(v)) std::swap(u, v);
  T g{1}, h{1};
  while (effective_degree(v) >= 0) {
    int delta = effective_degree(u) - effective_degree(v);
    auto r = reduce<division::pseudo, false>(u, v);
    auto degree = effective_degree(r);
    if (degree < 0) return normalize(v);
    if (degree == 0) {
      r[P::degree] = T{1};
      return r;
    }
    T scale = product(g, power(h, delta));
    if (scale != T{1})
      for (auto &c : r) c = quotient(c, scale);
    u = v;
    v = r;
    g = u.coeff(effective_degree(u));
    if (delta == 1) h = g;
    if (delta > 1) h = quotient(power(g, delta), power(h, delta - 1));
  }
  return u;
}
} // namespace exact_detail

// TAOCP 4.6.1, pp. 424–427. Field GCDs are monic. Integer GCDs carry
// the GCD of the input contents and have positive leading coefficient.
template <integer_gcd Method = integer_gcd::primitive, class P, class Q>
  requires exact_detail::same_domain<P, Q> &&
           exact_detail::gcd_coefficient<typename P::value_type> &&
           (Method == integer_gcd::primitive || std::signed_integral<typename P::value_type>)
[[nodiscard]] constexpr auto exact_gcd(P const &a, Q const &b) {
  using namespace exact_detail;
  using T = typename P::value_type;
  constexpr int capacity = std::max(P::degree, Q::degree);
  auto u = normalize(buffer<capacity>(a));
  auto v = normalize(buffer<capacity>(b));
  if constexpr (Method == integer_gcd::subresultant) {
    u = subresultant(u, v);
  } else {
    while (effective_degree(v) >= 0) {
      constexpr auto mode = std::signed_integral<T> ? division::pseudo : division::ordinary;
      auto r = reduce<mode, false>(u, v);
      u = v;
      v = normalize(r);
    }
  }
  if constexpr (std::signed_integral<T>) {
    auto g = std::gcd(content(a), content(b));
    if (g != 0) {
      auto factor = from_magnitude<T>(g, false);
      for (auto &x : u) x = product(x, factor);
    }
  }
  return u;
}

namespace exact_detail {
template <class P> constexpr P derivative(P const &p) {
  using T = typename P::value_type;
  P out{};
  for (int i = 1, n = effective_degree(p); i <= n; ++i) {
    if (p.coeff(i) == T{}) continue;
    if constexpr (std::signed_integral<T>) {
      if (!std::in_range<T>(i)) throw std::overflow_error("derivative degree overflow");
    }
    out[P::degree - i + 1] = product(p.coeff(i), static_cast<T>(i));
  }
  return out;
}

template <class P> constexpr P exact_quotient(P const &a, P const &b) {
  auto qr = reduce<division::ordinary, true>(a, b);
  if (effective_degree(qr.remainder) >= 0)
    throw std::domain_error("nonzero polynomial remainder");
  return qr.quotient;
}
} // namespace exact_detail

template <class P> struct factorization_result {
  struct factor {
    P polynomial{};
    int multiplicity{};
  };
  // Signed content over Z, leading coefficient over a field.
  typename P::value_type scalar{1};
  std::array<factor, P::degree> factors{};
  std::size_t size{};
};

namespace exact_detail {
template <class P>
constexpr void squarefree_parts(P const &f, int weight, factorization_result<P> &result) {
  auto common = exact_gcd(f, derivative(f));
  auto w = exact_quotient(f, common);
  for (int multiplicity = 1; effective_degree(w) > 0; ++multiplicity) {
    auto y = exact_gcd(w, common);
    auto factor = exact_quotient(w, y);
    if (effective_degree(factor) > 0)
      result.factors[result.size++] = {factor, multiplicity * weight};
    common = exact_quotient(common, y);
    w = y;
  }
  if (effective_degree(common) > 0) {
    using T = typename P::value_type;
    if constexpr (requires(T x) { T::characteristic; T::inverse_frobenius(x); }) {
      // A vanishing derivative leaves only terms with exponent divisible by p.
      P root{};
      for (int i = 0; i <= effective_degree(common) / T::characteristic; ++i)
        root[P::degree - i] = T::inverse_frobenius(common.coeff(i * T::characteristic));
      squarefree_parts(root, weight * T::characteristic, result);
    } else {
      throw std::domain_error("positive characteristic requires inverse Frobenius");
    }
  }
}
} // namespace exact_detail

// TAOCP 4.6.2 ex. 34. Each entry groups the factors of one multiplicity.
// The zero polynomial has no finite factorization.
template <detail::extended_polynomial_operand P>
  requires exact_detail::gcd_coefficient<typename P::value_type>
[[nodiscard]] constexpr auto squarefree_decompose(P const &input) {
  using namespace exact_detail;
  int n = effective_degree(input);
  if (n < 0) throw std::domain_error("cannot factor the zero polynomial");
  auto f = normalize(buffer<P::degree>(input));
  factorization_result<decltype(f)> result{};
  result.scalar = quotient(input.coeff(n), f.coeff(n));
  squarefree_parts(f, 1, result);
  return result;
}

namespace exact_detail {
template <std::signed_integral T> constexpr T sum(T a, T b) {
  if ((b > 0 && a > std::numeric_limits<T>::max() - b) ||
      (b < 0 && a < std::numeric_limits<T>::min() - b))
    throw std::overflow_error("polynomial coefficient sum overflow");
  return a + b;
}
struct sign_variations {
  int last{}, count{};

  template <class P> constexpr void observe(P const &p, typename P::value_type x) {
    typename P::value_type y{};
    for (auto c : p) y = sum(product(y, x), c);
    int sign = (y > 0) - (y < 0);
    if (sign == 0) return;
    if (last != 0 && sign != last) ++count;
    last = sign;
  }
};
} // namespace exact_detail

// TAOCP 4.6.1, eq. (29). Count distinct real roots in (left, right] using
// exact endpoint signs of the squarefree polynomial's Sturm sequence.
template <detail::extended_polynomial_operand P>
  requires std::signed_integral<typename P::value_type>
[[nodiscard]] constexpr int sturm_count(P const &p, typename P::value_type left,
                                        typename P::value_type right) {
  using namespace exact_detail;
  if (left > right) throw std::domain_error("reversed root-count interval");
  auto u = normalize(buffer<P::degree>(p));
  if (effective_degree(u) < 0) throw std::domain_error("zero polynomial has infinitely many roots");
  if (effective_degree(u) == 0 || left == right) return 0;
  u = exact_quotient(u, exact_gcd(u, derivative(u)));
  auto v = normalize(derivative(u), false);
  sign_variations a{}, b{};
  while (true) {
    a.observe(u, left);
    b.observe(u, right);
    int n = effective_degree(v);
    if (n < 0) return a.count - b.count;
    // Algorithm R scales the ordinary remainder by lc(v)^(deg(u)-n+1).
    bool negative_scale = v.coeff(n) < 0 && (effective_degree(u) - n + 1) % 2;
    auto r = normalize(reduce<division::pseudo, false>(u, v), false);
    if (!negative_scale)
      for (auto &c : r) c = difference(typename P::value_type{}, c);
    u = v;
    v = r;
  }
}
} // namespace polygnition::polynomial
