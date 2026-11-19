// Compare three composition implementations with exact scalar operation counts.
// These deliberately share the scalar domain, so only the scheduling differs.
#include <iostream>
#include <polygnition/arithmetic.hpp>
#include <polygnition/dev/helpers.hpp>
#include <stdexcept>

namespace poly = polygnition::polynomial;
using counted = polygnition::dev::counted_scalar;

// Alternative 1: the library's fold, whose accumulator degree grows each step.
constexpr auto growing = [](auto const &p, auto const &q) {
  return poly::evaluate(poly::horner, p, q);
};

// Alternative 2: reserve the final capacity and track the active degree.
// This assumes a scalar coefficient algebra; recursive grading would need
// another layer of machinery beyond this otherwise compact implementation.
constexpr auto bounded = []<typename P, typename Q>(P const &p, Q const &q) {
  using T = typename P::value_type;
  constexpr int degree = P::degree * Q::degree;
  poly::polynomial_t<T, degree> accum{};
  accum.back() = p[0];
  int active = 0;
  for (int k = 1; k <= P::degree; ++k) {
    poly::polynomial_t<T, degree> next{};
    // The constant addend precedes products, as in fused Horner evaluation.
    next.back() = p[k];
    for (int i = 0; i <= active; ++i) {
      for (int j = 0; j <= Q::degree; ++j) {
        auto &slot = next[degree - i - j];
        slot = polygnition::fma(accum.coeff(i), q.coeff(j), slot);
      }
    }
    accum = next;
    active += Q::degree;
  }
  return accum;
};

// Alternative 3: build q, q², ... and sum c_i q^i independently.
template <int I, typename P, typename Q, typename Power, typename Sum>
constexpr auto sum_powers(P const &p, Q const &q, Power const &power,
                          Sum const &sum) {
  auto const next = sum + p.coeff(I) * power;
  if constexpr (I == P::degree)
    return next;
  else
    return sum_powers<I + 1>(p, q, power * q, next);
}
constexpr auto powers = []<typename P, typename Q>(P const &p, Q const &q) {
  auto const seed = poly::polynomial_t<typename P::value_type, 0>{p.back()};
  if constexpr (P::degree == 0)
    return seed;
  else
    return sum_powers<1>(p, q, q, seed);
};

// The prototypes, too, must remain usable in constant expressions.
constexpr auto t3 = poly::polynomial_t{4, 0, -3, 0};
constexpr auto t2 = poly::polynomial_t{2, 0, -1};
static_assert(growing(t3, t2) == bounded(t3, t2));
static_assert(growing(t3, t2) == powers(t3, t2));

template <int N, int M> void compare() {
  poly::polynomial_t<counted, N> p{};
  poly::polynomial_t<counted, M> q{};
  for (int i = 0; i <= N; ++i)
    p[i] = counted{(i % 3) - 1};
  for (int i = 0; i <= M; ++i)
    q[i] = counted{(i % 2) + 1};

  auto measure = [&](char const *name, auto compose) {
    counted::reset_counts();
    auto result = compose(p, q);
    std::cout << N << ',' << M << ',' << name << ',' << counted::multiplications
              << ',' << counted::additions << '\n';
    return result;
  };
  auto const a = measure("growing", growing);
  auto const b = measure("bounded", bounded);
  auto const c = measure("powers", powers);
  if (!poly::same_polynomial(a, b) || !poly::same_polynomial(a, c))
    throw std::logic_error("composition implementations disagree");
}

int main() {
  std::cout
      << "outer_degree,inner_degree,implementation,multiplications,additions\n";
  compare<3, 2>();
  compare<7, 3>();
  compare<12, 2>();
}
