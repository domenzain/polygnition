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
} // namespace polygnition::polynomial
