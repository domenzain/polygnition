#pragma once
#include "polygnition/prime_field.hpp"

namespace polygnition::polynomial {
namespace exact_detail {
template <class P> constexpr P mul_mod(P const &a, P const &b, P const &f) {
  return buffer<P::degree>(reduce<division::ordinary, false>(a * b, f));
}

template <class P> constexpr P pow_mod(P x, int n, P const &f) {
  P result{};
  result[P::degree] = typename P::value_type{1};
  return detail::binary_power(result, x, n, [&](auto const &a, auto const &b) {
    return mul_mod(a, b, f);
  });
}

// TAOCP 4.6.2 B2, eqs. (11)–(13). Column j encodes x^(pj) - x^j mod f.
template <class P> constexpr auto berlekamp_matrix(P const &f, int n) {
  using F = typename P::value_type;
  constexpr int N = P::degree;
  std::array<std::array<F, N>, N> matrix{};
  P x{}, column{};
  x[N - 1] = F{1};
  column[N] = F{1};
  auto xp = pow_mod(x, F::characteristic, f);
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) matrix[i][j] = column.coeff(i);
    matrix[j][j] = matrix[j][j] - F{1};
    if (j + 1 < n) column = mul_mod(column, xp, f);
  }
  return matrix;
}

// B3: one free column per independent polynomial b with b^p = b mod f.
template <class Matrix, class Pivots>
constexpr int echelon(Matrix &a, Pivots &pivot, int n) {
  int rank = 0;
  for (int col = 0; col < n; ++col) {
    int row = rank;
    while (row < n && a[row][col] == 0) ++row;
    if (row == n) continue;
    std::swap(a[row], a[rank]);
    auto lead = a[rank][col];
    for (int j = col; j < n; ++j) a[rank][j] = a[rank][j] / lead;
    for (int i = 0; i < n; ++i) {
      if (i == rank) continue;
      auto weight = a[i][col];
      if (weight != 0)
        for (int j = col; j < n; ++j) a[i][j] = a[i][j] - weight * a[rank][j];
    }
    pivot[rank++] = col;
  }
  return rank;
}

template <class P>
constexpr void split_berlekamp(P const &f, int multiplicity, factorization_result<P> &out) {
  using F = typename P::value_type;
  constexpr int N = P::degree;
  auto first = out.size;
  out.factors[out.size++] = {f, multiplicity};
  int n = effective_degree(f);
  if (n <= 1) return;
  auto a = berlekamp_matrix(f, n);
  std::array<int, N> pivot{};
  int rank = echelon(a, pivot, n);
  auto target = first + static_cast<std::size_t>(n - rank);
  for (int col = 0; out.size < target && col < n; ++col) {
    if (std::find(pivot.begin(), pivot.begin() + rank, col) != pivot.begin() + rank) continue;
    P basis{};
    basis[N - col] = F{1};
    for (int i = 0; i < rank; ++i) basis[N - pivot[i]] = -a[i][col];
    // B4: separate factors according to the constant represented by this basis vector.
    if (effective_degree(basis) == 0) continue;
    for (int residue = 0; out.size < target && residue < F::characteristic; ++residue) {
      auto shifted = basis;
      shifted[N] = shifted[N] - F{residue};
      auto end = out.size;
      for (auto i = first; i < end; ++i) {
        auto &part = out.factors[i].polynomial;
        if (effective_degree(part) == 1) continue;
        auto g = exact_gcd(part, shifted);
        if (effective_degree(g) > 0 && effective_degree(g) < effective_degree(part)) {
          out.factors[out.size++] = {exact_quotient(part, g), multiplicity};
          part = g;
        }
      }
    }
  }
}
} // namespace exact_detail

// TAOCP 4.6.2 B1–B4 (pp. 441–442). The O(p) splitting loop favors small primes.
template <detail::extended_polynomial_operand P>
  requires requires { P::value_type::characteristic; } &&
           std::same_as<typename P::value_type, prime_field<P::value_type::characteristic>>
[[nodiscard]] constexpr auto factor_mod_prime(P const &p) {
  auto groups = squarefree_decompose(p);
  decltype(groups) out{};
  out.scalar = groups.scalar;
  for (std::size_t i = 0; i < groups.size; ++i)
    exact_detail::split_berlekamp(groups.factors[i].polynomial, groups.factors[i].multiplicity, out);
  return out;
}

namespace exact_detail {
// At consecutive integer nodes, Newton divided differences divide by the
// order. An integer-coefficient polynomial has integral divided differences.
template <class P>
constexpr std::optional<P> interpolate_divisor(P const &f, int d, typename P::value_type sample,
                                               std::array<typename P::value_type, P::degree + 1> y) {
  using T = typename P::value_type;
  // Values at 0,...,d-1 determine the lower Newton coefficients. The
  // coefficient of x(x-1)...(x-d+1) is the known leading coefficient y[d].
  for (int order = 1; order < d; ++order)
    for (int i = d - 1; i >= order; --i) {
      auto delta = difference(y[i], y[i - 1]);
      if (delta % order != 0) return {};
      y[i] = delta / order;
    }
  // The extra sample at d rejects candidates before expanding their
  // coefficients or carrying out potentially much larger divisions.
  T at_d = y[d];
  for (int i = d - 1; i >= 0; --i)
    at_d = sum(product(at_d, static_cast<T>(d - i)), y[i]);
  if (at_d == 0 || (at_d != -1 && sample % at_d != 0)) return {};
  P g{};
  for (int i = d; i >= 0; --i) {
    // Replace g(x) by (x-i)g(x)+y_i, descending to preserve the old coefficients.
    for (int j = d - i; j >= 0; --j) {
      auto shift = product(static_cast<T>(i), g.coeff(j));
      g[P::degree - j] = difference(j == 0 ? y[i] : g.coeff(j - 1), shift);
    }
  }
  // A divisor of the primitive input is already primitive (Gauss's lemma).
  if (reduce<division::divisibility, true>(f, g)) return g;
  return {};
}

template <class P> constexpr std::optional<P> integer_divisor(P const &f) {
  using T = typename P::value_type;
  static_assert(std::same_as<T, std::intmax_t>); // Every integer sample node fits.
  using U = std::make_unsigned_t<T>;
  int n = effective_degree(f);
  std::array<T, P::degree + 1> samples{}, values{};
  for (int i = 0; i <= n / 2; ++i) {
    for (auto c : f) samples[i] = sum(product(samples[i], static_cast<T>(i)), c);
    if (samples[i] == 0) {
      P linear{};
      linear[P::degree - 1] = 1;
      linear[P::degree] = -static_cast<T>(i);
      return linear;
    }
  }
  // Kronecker's enumeration (TAOCP 4.6.2, pp. 449–450): a divisor of
  // degree d takes divisors of f(i) as its values at i = 0,...,d-1.
  // Its positive leading coefficient divides lc(f).
  for (int d = 1; d <= n / 2; ++d) {
    auto choose = [&](auto const &self, int i) -> std::optional<P> {
      if (i > d) return interpolate_divisor(f, d, samples[d], values);
      U bound = magnitude(i == d ? f.coeff(n) : samples[i]);
      auto try_magnitude = [&](U value) -> std::optional<P> {
        if (value <= static_cast<U>(std::numeric_limits<T>::max())) {
          values[i] = static_cast<T>(value);
          if (auto result = self(self, i + 1)) return result;
          if (i == d) return {}; // Positive-leading primitive factors.
        }
        values[i] = from_magnitude<T>(value, true);
        return self(self, i + 1);
      };
      for (U v = 1; v <= bound / v; ++v) {
        if (bound % v != 0) continue;
        if (auto result = try_magnitude(v)) return result;
        if (bound / v != v)
          if (auto result = try_magnitude(bound / v)) return result;
      }
      return {};
    };
    if (auto g = choose(choose, 0)) return g;
  }
  return {};
}
template <class P>
constexpr void split_integers(P f, factorization_result<P> &out) {
  while (effective_degree(f) > 1) {
    auto g = integer_divisor(f);
    if (!g) break;
    // The first divisor in an increasing-degree search is irreducible.
    // Remove all its copies before searching the cofactor for another.
    int copies = 0;
    while (auto q = reduce<division::divisibility, true>(f, *g)) {
      f = *q;
      ++copies;
    }
    out.factors[out.size++] = {*g, copies};
  }
  if (effective_degree(f) > 0)
    out.factors[out.size++] = {f, 1};
}

template <class P, class Split>
constexpr auto factor_integer_with(P const &input, Split split) {
  using T = typename P::value_type;
  constexpr int N = P::degree;
  polynomial_t<std::intmax_t, N> widened{};
  std::copy(input.begin(), input.end(), widened.begin());
  int n = effective_degree(widened);
  if (n < 0) throw std::domain_error("cannot factor the zero polynomial");
  auto primitive = normalize(widened);
  factorization_result<decltype(widened)> full{};
  if (n > 0) split(primitive, full);
  factorization_result<polynomial_t<T, N>> out{};
  auto narrow = [](std::intmax_t c) -> T {
    if (!std::in_range<T>(c)) throw std::overflow_error("integer factor coefficient overflow");
    return static_cast<T>(c);
  };
  out.scalar = narrow(quotient(widened.coeff(n), primitive.coeff(n)));
  out.size = full.size;
  for (std::size_t i = 0; i < full.size; ++i) {
    out.factors[i].multiplicity = full.factors[i].multiplicity;
    std::ranges::transform(full.factors[i].polynomial, out.factors[i].polynomial.begin(), narrow);
  }
  return out;
}
} // namespace exact_detail

// Complete low-degree factorization over Z by divisor enumeration.
template <detail::extended_polynomial_operand P>
  requires std::signed_integral<typename P::value_type>
[[nodiscard]] constexpr auto factor_integer(P const &input) {
  return exact_detail::factor_integer_with(input, [](auto const &f, auto &out) {
    exact_detail::split_integers(f, out);
  });
}
} // namespace polygnition::polynomial
