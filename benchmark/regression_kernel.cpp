// Compiled twice, with distinct polygnition namespaces, so both revisions can
// be measured in one process without ODR/linker coalescing between revisions.
#include <array>
#include <complex>
#include <cstdint>
#include <functional>
#include <numeric>
#include <polygnition/prepared.hpp>
#include <polygnition/taylor.hpp>
#include <span>
#include <vector>

namespace poly = polygnition::polynomial;
namespace {
template <typename T, int N> auto coefficients(double seed) {
  poly::polynomial_t<T, N> p{};
  for (int i = 0; i <= N; ++i)
    p[i] = static_cast<T>(static_cast<double>(i + 1) * (0.001 + seed * 0.0001));
  return p;
}

template <typename T, typename Evaluator>
double chain(Evaluator const &evaluate, std::uint64_t iterations, double seed) {
  T x = static_cast<T>(seed);
  for (std::uint64_t i = 0; i < iterations; ++i)
    x = T{0.125} + T{0.0625} * evaluate(x);
  return static_cast<double>(x);
}

template <typename T, int N, typename Algorithm = decltype(poly::automatic)>
double scalar(std::uint64_t iterations, double seed,
              Algorithm algorithm = poly::automatic) {
  auto const p = coefficients<T, N>(seed);
  return chain<T>([&](T x) { return poly::evaluate(algorithm, p, x); },
                  iterations, seed);
}

template <int N, bool ComplexCoefficients,
          typename Algorithm = decltype(poly::automatic)>
double complex_point(std::uint64_t iterations, double seed,
                     Algorithm algorithm = poly::automatic) {
  using C =
      std::conditional_t<ComplexCoefficients, std::complex<double>, double>;
  auto p = coefficients<C, N>(seed);
  if constexpr (ComplexCoefficients)
    for (auto &c : p)
      c += std::complex<double>{0.0, seed * 0.01};
  auto x = std::complex<double>{seed, seed * 0.25};
  for (std::uint64_t i = 0; i < iterations; ++i)
    x = std::complex<double>{0.125, 0.03125} +
        0.0625 * poly::evaluate(algorithm, p, x);
  return x.real() + x.imag();
}

template <int N, int Order>
double taylor(std::uint64_t iterations, double seed) {
  auto const p = coefficients<double, N>(seed);
  double x = seed;
  for (std::uint64_t i = 0; i < iterations; ++i) {
    auto argument = poly::taylor_series<double, Order>{};
    argument.back() = x;
    argument.template coeff<1>() = 1.0;
    auto const result = p(argument);
    x = 0.125 +
        0.0625 * (result.coeff(0) + result.template derivative<Order>());
  }
  return x;
}

double multivariate(std::uint64_t iterations, double seed) {
  using inner = poly::polynomial_t<double, 2>;
  auto const p = poly::polynomial_t<inner, 2>{
      coefficients<double, 2>(seed), coefficients<double, 2>(seed + 0.1),
      coefficients<double, 2>(seed + 0.2)};
  return chain<double>([&](double x) { return p(x, x * 0.5); }, iterations,
                       seed);
}

double motzkin(std::uint64_t iterations, double seed) {
  auto const p = poly::polynomial_t{1.0, 2.0, 3.0, 4.0, 5.0 + seed};
  auto const prepared = poly::prepare(poly::motzkin, p);
  return chain<double>([&](double x) { return prepared(x) * 0.001; },
                       iterations, seed);
}

double knuth_eve(std::uint64_t iterations, double seed) {
  auto const p = poly::polynomial_t{2.0, 3.0, 4.0, -7.0, -70.0, -29.0 + seed};
  auto const prepared = poly::preprocess_knuth_eve(p, std::array{5.0, -7.0});
  return chain<double>([&](double x) { return prepared(x) * 0.001; },
                       iterations, seed);
}

template <bool Borrowed, typename P> auto prepare_horner(P const &p) {
  if constexpr (Borrowed)
    return poly::prepare(poly::horner, std::cref(p));
  else
    return poly::prepare(poly::horner, p);
}

template <bool Borrowed> double reuse(std::uint64_t iterations, double seed) {
  auto const p = coefficients<double, 80>(seed);
  return chain<double>(prepare_horner<Borrowed>(p), iterations, seed);
}

template <bool Borrowed> double capture(std::uint64_t iterations, double seed) {
  auto p = coefficients<double, 80>(seed);
  double sum = 0;
  for (std::uint64_t i = 0; i < iterations; ++i) {
    p.back() += 1e-12;
    auto prepared = prepare_horner<Borrowed>(p);
    // Model an escaping evaluator: force its representation to be materialized.
    asm volatile("" : : "g"(&prepared) : "memory");
    sum += prepared.representation.back();
  }
  return sum;
}

template <typename T, int N, std::size_t Count, bool Prepared = false>
double batch(std::uint64_t iterations, double seed) {
  auto const p = coefficients<T, N>(seed);
  std::vector<T> xs(Count), out(Count);
  for (std::size_t i = 0; i < Count; ++i)
    xs[i] = static_cast<T>(0.25 + seed + (i % 23) * 0.001);
  auto const prepared =
      poly::prepare(poly::automatic, p, poly::for_throughput_argument<T>);
  double sum = 0;
  for (std::uint64_t i = 0; i < iterations / Count; ++i) {
    if constexpr (Prepared)
      (void)prepared(poly::batch_input(xs), poly::batch_output(out));
    else
      (void)poly::evaluate(poly::automatic, p, poly::batch_input(xs),
                           poly::batch_output(out));
    asm volatile("" : : "g"(out.data()) : "memory");
    sum += static_cast<double>(out[i % Count]);
  }
  return sum;
}

template <int N, bool Split>
double complex_batch(std::uint64_t iterations, double seed) {
  constexpr std::size_t count = 8192;
  auto const p = coefficients<double, N>(seed);
  std::vector<double> real(count, 0.25 + seed), imag(count, seed * 0.1);
  std::vector<double> out_real(count), out_imag(count);
  std::vector<std::complex<double>> xs(count, {0.25 + seed, seed * 0.1}),
      out(count);
  double sum = 0;
  for (std::uint64_t i = 0; i < iterations / count; ++i) {
    if constexpr (Split) {
      (void)poly::evaluate(poly::automatic, p, std::span<double const>{real},
                           std::span<double const>{imag}, std::span{out_real},
                           std::span{out_imag});
      asm volatile(""
                   :
                   : "g"(out_real.data()), "g"(out_imag.data())
                   : "memory");
      sum += out_real[i % count] + out_imag[i % count];
    } else {
      (void)poly::evaluate(poly::automatic, p, poly::batch_input(xs),
                           poly::batch_output(out));
      asm volatile("" : : "g"(out.data()) : "memory");
      sum += out[i % count].real() + out[i % count].imag();
    }
  }
  return sum;
}

using kernel = double (*)(std::uint64_t, double);
constexpr kernel cases[]{
#define PG_CASE(name, quantum, ...)                                            \
  +[](std::uint64_t iterations, double seed) { return __VA_ARGS__; },
#ifndef PG_CASES_FILE
#define PG_CASES_FILE "regression_cases.inc"
#endif
#include PG_CASES_FILE
#undef PG_CASE
};
} // namespace

#define PG_CONCAT_(a, b) a##b
#define PG_CONCAT(a, b) PG_CONCAT_(a, b)
extern "C" double
PG_CONCAT(PG_VARIANT, _run)(int index, std::uint64_t iterations, double seed) {
  return cases[index](iterations, seed);
}
