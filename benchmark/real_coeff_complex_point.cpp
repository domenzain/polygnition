#include <benchmark/benchmark.h>
#include <complex>
#include <polygnition/dev/helpers.hpp>
#include <polygnition/poly.hpp>

namespace poly = polygnition::polynomial;

template <auto Algorithm, int N>
static void bm_complex_eval(benchmark::State &state) {
  auto p = polygnition::dev::iota_poly<double, N>();

  // Stay inside the unit disk so every registered degree has finite results.
  auto z = std::complex<double>{0.23456789, 0.3456789};
  benchmark::DoNotOptimize(p);

  for (auto _ : state) {
    benchmark::DoNotOptimize(z);
    auto r = poly::evaluate(Algorithm, p, z);
    benchmark::DoNotOptimize(r);
  }

  state.counters["n"] = N;
  state.SetItemsProcessed(state.iterations() * static_cast<int64_t>(N + 1));
  state.counters["coeff_per_sec"] =
      benchmark::Counter(static_cast<double>(N + 1),
                         benchmark::Counter::kIsIterationInvariantRate);
}

#define INSTANTIATE(N)                                                         \
  BENCHMARK_TEMPLATE(bm_complex_eval, poly::horner, N)                         \
      ->Name("real_coeff_complex_point/horner/n=" #N);                         \
  BENCHMARK_TEMPLATE(bm_complex_eval, poly::knuth, N)                          \
      ->Name("real_coeff_complex_point/knuth/n=" #N);

INSTANTIATE(1)
INSTANTIATE(2)
INSTANTIATE(4)
INSTANTIATE(8)
INSTANTIATE(16)
INSTANTIATE(32)
INSTANTIATE(64)
INSTANTIATE(128)
INSTANTIATE(256)
INSTANTIATE(512)
INSTANTIATE(1024)
