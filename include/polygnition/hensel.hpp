#pragma once
#include "polygnition/factor.hpp"

namespace polygnition::polynomial {
namespace exact_detail {
using residue_word = std::uintmax_t;

// Residues stay in [0,m), including when their mathematical product exceeds
// a machine word. Small products use a single multiplication and reduction.
constexpr residue_word add_mod(residue_word a, residue_word b, residue_word m) {
  return a >= m - b ? a - (m - b) : a + b;
}
constexpr residue_word times_mod(residue_word a, residue_word b,
                                 residue_word m) {
  if (!b || a <= std::numeric_limits<residue_word>::max() / b)
    return a * b % m;
  residue_word result{};
  while (b) {
    if (b & 1)
      result = add_mod(result, a, m);
    b >>= 1;
    if (b)
      a = add_mod(a, a, m);
  }
  return result;
}
constexpr residue_word positive_residue(std::intmax_t value, residue_word m) {
  auto r = magnitude(value) % m;
  return value < 0 && r ? m - r : r;
}

template <class P>
constexpr auto coefficient_mod(P const &g, P const &h, int degree,
                               residue_word m) {
  residue_word value{};
  for (int j = 0; j <= degree; ++j) {
    auto x = static_cast<residue_word>(g.coeff(j)),
         y = static_cast<residue_word>(h.coeff(degree - j));
    value = add_mod(value, times_mod(x, y, m), m);
  }
  return value;
}

// For primitive f, the coefficients of lc(f) times any monic rational factor
// are bounded by lc(f) * 2^deg(f) * ||f||_1 (TAOCP 4.6.2 ex. 20).
template <class P> constexpr residue_word lift_modulus(P const &f, int prime) {
  residue_word limit =
      static_cast<residue_word>(std::numeric_limits<std::intmax_t>::max());
  residue_word bound{};
  for (auto c : f) {
    if (magnitude(c) > limit - bound)
      return 0;
    bound += magnitude(c);
  }
  int n = effective_degree(f);
  auto lead = magnitude(f.coeff(n));
  if (bound > limit / lead)
    return 0;
  bound *= lead;
  for (int i = 0; i <= n; ++i) {
    if (bound > limit / 2)
      return 0;
    bound *= 2;
  }
  residue_word m = static_cast<residue_word>(prime);
  while (m <= bound) {
    if (m > limit / static_cast<residue_word>(prime))
      return 0;
    m *= static_cast<residue_word>(prime);
  }
  return m;
}

// An extended Euclidean pass supplies the inverse of h modulo the coprime g.
template <class P> constexpr P inverse_mod(P h, P const &g) {
  P r0 = g, r1 = reduce<division::ordinary, false>(h, g), t0{}, t1{};
  t1[P::degree] = 1;
  while (effective_degree(r1) >= 0) {
    auto qr = reduce<division::ordinary, true>(r0, r1);
    auto t = t0 - mul_mod(qr.quotient, t1, g);
    r0 = r1;
    r1 = qr.remainder;
    t0 = t1;
    t1 = t;
  }
  if (effective_degree(r0) != 0)
    throw std::logic_error("noncoprime Hensel factors");
  for (auto &c : t0)
    c = c / r0.coeff(0);
  return t0;
}

// TAOCP 4.6.2 ex. 22. With f = G*H mod m, E = (f-G*H)/m mod p,
// choose A = E/H mod g and B = (E-A*h)/g. Then G+m*A, H+m*B lift one digit.
template <class Z, class P>
constexpr Z hensel_factor(Z const &f, P const &g, P const &h,
                          residue_word target) {
  using F = typename P::value_type;
  constexpr int N = Z::degree;
  Z G{}, H{};
  for (int i = 0; i <= N; ++i) {
    G[i] = g[i].residue();
    H[i] = h[i].residue();
  }
  auto inverse = inverse_mod(h, g);
  for (residue_word m = F::characteristic; m < target; m *= F::characteristic) {
    residue_word next = m * F::characteristic;
    P error{};
    for (int j = 0; j <= effective_degree(f); ++j) {
      auto gh = coefficient_mod(G, H, j, next);
      auto delta =
          add_mod(positive_residue(f.coeff(j), next), gh ? next - gh : 0, next);
      if (delta % m)
        throw std::logic_error("inconsistent Hensel lift");
      error[N - j] = F{delta / m};
    }
    auto A = mul_mod(error, inverse, g);
    auto B = exact_quotient(buffer<N>(error - A * h), g);
    for (int i = 0; i <= N; ++i) {
      G[i] += static_cast<std::intmax_t>(m * A[i].residue());
      H[i] += static_cast<std::intmax_t>(m * B[i].residue());
    }
  }
  return G;
}

template <class P>
constexpr std::optional<P> recombine(P const &f,
                                     std::array<P, P::degree> const &lifts,
                                     int count, residue_word m) {
  constexpr int N = P::degree;
  auto lead = positive_residue(f.coeff(effective_degree(f)), m);
  P one{};
  one[N] = 1;
  auto subset = [&](auto const &self, P const &current, int start,
                    int left) -> std::optional<P> {
    if (left == 0) {
      P candidate{};
      for (int i = 0; i <= N; ++i) {
        auto r = times_mod(lead, static_cast<residue_word>(current[i]), m);
        candidate[i] = r > m / 2 ? -static_cast<std::intmax_t>(m - r)
                                 : static_cast<std::intmax_t>(r);
      }
      candidate = normalize(candidate);
      if (reduce<division::divisibility, true>(f, candidate))
        return candidate;
      return {};
    }
    for (int i = start; i <= count - left; ++i) {
      P next{};
      for (int j = 0; j <= N; ++j)
        next[N - j] = static_cast<std::intmax_t>(
            coefficient_mod(current, lifts[i], j, m));
      if (auto answer = self(self, next, i + 1, left - 1))
        return answer;
    }
    return {};
  };
  for (int size = 1; size <= count / 2; ++size)
    if (auto g = subset(subset, one, 0, size))
      return g;
  return {};
}

template <int Prime, class P> constexpr auto modulo_prime(P const &p) {
  polynomial_t<prime_field<Prime>, P::degree> mod{};
  for (int i = 0; i <= P::degree; ++i) mod[i] = prime_field<Prime>{p[i]};
  return mod;
}

template <class P, class F> constexpr bool squarefree_image(P const &p, F const &mod) {
  return effective_degree(mod) == effective_degree(p) &&
         effective_degree(exact_gcd(mod, derivative(mod))) == 0;
}

template <int Prime, class P>
constexpr void split_modular(P const &f, factorization_result<P> &out) {
  constexpr int N = P::degree;
  int n = effective_degree(f);
  if (n <= 1) {
    out.factors[out.size++] = {f, 1};
    return;
  }
  auto mod = modulo_prime<Prime>(f);
  // Bad primes lose the leading coefficient or merge distinct factors.
  if (!squarefree_image(f, mod)) {
    split_integers(f, out);
    return;
  }
  auto factors = factor_mod_prime(mod);
  if (factors.size > 1) {
    auto m = lift_modulus(f, Prime);
    if (!m) {
      split_integers(f, out);
      return;
    }
    std::array<P, N> lifts{};
    for (std::size_t i = 0; i < factors.size; ++i) {
      auto const &g = factors.factors[i].polynomial;
      lifts[i] = hensel_factor(f, g, exact_quotient(mod, g), m);
    }
    if (auto g = recombine(f, lifts, static_cast<int>(factors.size), m)) {
      split_modular<Prime>(*g, out);
      split_modular<Prime>(exact_quotient(f, *g), out);
      return;
    }
  }
  out.factors[out.size++] = {f, 1};
}
} // namespace exact_detail

// TAOCP 4.6.2 F1–F3. Factor over the integers using a selected auxiliary
// prime, Hensel lifting, centered reconstruction and exact divisibility tests.
template <int Prime, detail::extended_polynomial_operand P>
  requires(exact_detail::is_prime(Prime) &&
           std::signed_integral<typename P::value_type>)
[[nodiscard]] constexpr auto factor_integer_modular(P const &input) {
  return exact_detail::factor_integer_with(
      input, [](auto const &f, auto &out) {
        exact_detail::split_modular<Prime>(f, out);
      });
}
} // namespace polygnition::polynomial
