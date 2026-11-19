#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <polygnition/dev/helpers.hpp>
#include <polygnition/prepared.hpp>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

namespace poly = polygnition::polynomial;
namespace dev = polygnition::dev;

#ifndef POLYGNITION_FULL_BATCH_THROUGHPUT_SWEEP
#define POLYGNITION_FULL_BATCH_THROUGHPUT_SWEEP 0
#endif

namespace {
template <typename T> inline void do_not_optimize(T const &value) {
#if defined(__GNUC__) || defined(__clang__)
  asm volatile("" : : "g"(value) : "memory");
#else
  (void)value;
#endif
}

struct row_t {
  std::string_view profile;
  std::string_view mode;
  int degree;
  int element_bits;
  int lanes;
  int unroll;
  int native_lane_count;
  double ns_per_eval;
};

[[nodiscard]] constexpr auto configured_profile_name() -> std::string_view {
  using enum polygnition::target::profile;
  switch (polygnition::target::configured) {
  case generic:
    return "generic";
  case x86_intel_coffee_lake:
    return "x86_intel_coffee_lake";
  case x86_intel_icelake_avx512:
    return "x86_intel_icelake_avx512";
  case x86_amd_zen3:
    return "x86_amd_zen3";
  case x86_amd_zen2:
    return "x86_amd_zen2";
  case arm64_generic:
    return "arm64_generic";
  }
  return "generic";
}

template <typename T> [[nodiscard]] consteval auto element_bits() -> int {
  return static_cast<int>(sizeof(T) * CHAR_BIT);
}

template <int N, typename T, typename Algorithm>
[[gnu::noinline]] auto scalar_loop(Algorithm algorithm,
                                   poly::polynomial_t<T, N> const &p,
                                   std::span<T const> xs, int reps)
    -> double {
  auto sum = 0.0;
  for (auto r = 0; r < reps; ++r) {
    for (auto const x : xs) {
      sum += static_cast<double>(poly::evaluate(algorithm, p, x));
    }
  }
  return sum;
}

template <int N, typename T>
[[gnu::noinline]] auto scalar_automatic_loop(
    poly::polynomial_t<T, N> const &p, std::span<T const> xs,
    int reps) -> double {
  auto sum = 0.0;
  for (auto r = 0; r < reps; ++r) {
    for (auto const x : xs) {
      sum += static_cast<double>(p(x));
    }
  }
  return sum;
}

template <int N, typename T, typename Algorithm>
[[gnu::noinline]] auto batch_loop(Algorithm algorithm,
                                  poly::polynomial_t<T, N> const &p,
                                  std::span<T const> xs, std::span<T> out,
                                  int reps) -> double {
  auto sum = 0.0;
  for (auto r = 0; r < reps; ++r) {
    auto const produced = poly::evaluate(algorithm, p, xs, out);
    sum += static_cast<double>(std::reduce(produced.begin(), produced.end(), T{}));
  }
  return sum;
}

template <int N, typename T, std::size_t LaneCount, std::size_t Unroll,
          typename Algorithm>
[[gnu::noinline]] auto
batch_width_loop(Algorithm algorithm, poly::polynomial_t<T, N> const &p,
                 std::span<T const> xs, std::span<T> out, int reps) -> double {
  auto sum = 0.0;
  using plan = poly::detail::tuned_batch_plan_t<
      polygnition::target::configured, T, Algorithm,
      static_cast<int>(LaneCount), static_cast<int>(Unroll)>;
  auto const evaluator = poly::bind(algorithm, p);
  for (auto r = 0; r < reps; ++r) {
    auto const produced = poly::detail::map_batch(plan{}, evaluator, xs, out);
    sum += static_cast<double>(std::reduce(produced.begin(), produced.end(), T{}));
  }
  return sum;
}

template <typename Prepared, typename T>
[[gnu::noinline]] auto prepared_batch_loop(Prepared const &prepared,
                                           std::span<T const> xs,
                                           std::span<T> out, int reps)
    -> double {
  auto sum = 0.0;
  for (auto r = 0; r < reps; ++r) {
    auto const produced = prepared(poly::batch_input(xs),
                                   poly::batch_output(out));
    sum += static_cast<double>(
        std::reduce(produced.begin(), produced.end(), T{}));
  }
  return sum;
}

template <int N>
[[gnu::noinline]] auto complex_scalar_knuth_loop(
    poly::polynomial_t<double, N> const &p,
    std::span<std::complex<double> const> zs, int reps) -> double {
  auto sum = 0.0;
  for (auto r = 0; r < reps; ++r) {
    for (auto const z : zs) {
      auto const y = poly::evaluate(poly::knuth, p, z);
      sum += y.real() + y.imag();
    }
  }
  return sum;
}

template <int N>
[[gnu::noinline]] auto complex_batch_knuth_loop(
    poly::polynomial_t<double, N> const &p,
    std::span<std::complex<double> const> zs,
    std::span<std::complex<double>> out, int reps) -> double {
  auto sum = 0.0;
  for (auto r = 0; r < reps; ++r) {
    auto const produced = poly::evaluate(poly::knuth, p, zs, out);
    for (auto const y : produced) {
      sum += y.real() + y.imag();
    }
  }
  return sum;
}

template <int N>
[[gnu::noinline]] auto complex_batch_knuth_split_loop(
    poly::polynomial_t<double, N> const &p, std::span<double const> real,
    std::span<double const> imag, std::span<double> out_real,
    std::span<double> out_imag, int reps) -> double {
  auto sum = 0.0;
  for (auto r = 0; r < reps; ++r) {
    auto const produced =
        poly::evaluate(poly::knuth, p, real, imag, out_real, out_imag);
    sum += std::reduce(produced.real.begin(), produced.real.end(), 0.0);
    sum += std::reduce(produced.imag.begin(), produced.imag.end(), 0.0);
  }
  return sum;
}

template <typename Fn>
[[nodiscard]] auto measure(Fn &&fn, std::int64_t evaluations) -> double {
  auto const start = std::chrono::steady_clock::now();
  auto const sum = fn();
  auto const stop = std::chrono::steady_clock::now();
  do_not_optimize(sum);
  return std::chrono::duration<double, std::nano>(stop - start).count() /
         static_cast<double>(evaluations);
}

template <int N, typename T>
[[nodiscard]] auto probe(std::span<T const> xs, std::span<T> out,
                         int reps) {
  auto const p = dev::iota_poly<T, N>(T{0.001}, T{0.001});
  auto const evaluations = static_cast<std::int64_t>(xs.size()) * reps;
  do_not_optimize(scalar_loop(poly::horner, p, xs, 1));
  do_not_optimize(scalar_automatic_loop(p, xs, 1));
  do_not_optimize(batch_loop(poly::automatic, p, xs, out, 1));
  auto const prepared = poly::prepare(poly::automatic, p,
                                      poly::for_throughput_argument<T>);
  do_not_optimize(prepared_batch_loop(prepared, xs, out, 1));

  auto rows = std::vector<row_t>{};
  rows.reserve(72);
  auto const push = [&](std::string_view mode, int lanes, int unroll,
                        double ns_per_eval) {
    rows.push_back(row_t{configured_profile_name(), mode, N, element_bits<T>(),
                         lanes, unroll,
                         poly::detail::native_batch_lane_count<T>(),
                         ns_per_eval});
  };

  push("scalar_horner", 1, 1,
       measure([&] { return scalar_loop(poly::horner, p, xs, reps); },
               evaluations));
  push("scalar_auto_latency", 1, 1,
       measure([&] { return scalar_automatic_loop(p, xs, reps); },
               evaluations));
  using automatic_batch_selection =
      poly::detail::selected_batch_t<poly::polynomial_t<T, N>, T>;
  push("batch_auto_throughput", automatic_batch_selection::lanes,
       automatic_batch_selection::unroll,
       measure([&] { return batch_loop(poly::automatic, p, xs, out, reps); },
               evaluations));
  using prepared_plan = typename decltype(prepared)::plan_type;
  push("batch_prepared_throughput", prepared_plan::lanes,
       prepared_plan::unroll,
       measure([&] { return prepared_batch_loop(prepared, xs, out, reps); },
               evaluations));

  auto const append_candidate = [&]<std::size_t LaneCount, std::size_t Unroll,
                                  typename Algorithm>(std::string_view mode,
                                                      Algorithm algorithm) {
    push(mode, static_cast<int>(LaneCount), static_cast<int>(Unroll),
         measure([&] {
           return batch_width_loop<N, T, LaneCount, Unroll>(algorithm, p, xs,
                                                            out, reps);
         },
                 evaluations));
  };

  auto const append_sweep = [&]<std::size_t LaneCount, std::size_t Unroll>() {
    if constexpr (LaneCount <= static_cast<std::size_t>(
                      poly::detail::native_batch_lane_count<T>())) {
      append_candidate.template operator()<LaneCount, Unroll>(
          "batch_explicit_horner", poly::horner);
      append_candidate.template operator()<LaneCount, Unroll>("batch_dorn2",
                                                              poly::dorn<2>);
      append_candidate.template operator()<LaneCount, Unroll>("batch_dorn4",
                                                              poly::dorn<4>);
      append_candidate.template operator()<LaneCount, Unroll>("batch_dorn5",
                                                              poly::dorn<5>);
      append_candidate.template operator()<LaneCount, Unroll>("batch_dorn6",
                                                              poly::dorn<6>);
    }
  };

  if constexpr (POLYGNITION_FULL_BATCH_THROUGHPUT_SWEEP != 0) {
    append_sweep.template operator()<1, 1>();
    append_sweep.template operator()<2, 1>();
    append_sweep.template operator()<2, 2>();
    append_sweep.template operator()<2, 4>();
    append_sweep.template operator()<2, 8>();
    append_sweep.template operator()<4, 1>();
    append_sweep.template operator()<4, 2>();
    append_sweep.template operator()<4, 4>();
    append_sweep.template operator()<4, 8>();
    append_sweep.template operator()<8, 1>();
    append_sweep.template operator()<8, 2>();
    append_sweep.template operator()<8, 4>();
    append_sweep.template operator()<8, 8>();
  } else {
    constexpr auto lanes =
        static_cast<std::size_t>(poly::detail::default_batch_lane_count<T>());
    append_candidate.template operator()<lanes, 4>("batch_explicit_horner",
                                                   poly::horner);
    append_candidate.template operator()<lanes, 4>("batch_dorn4",
                                                   poly::dorn<4>);
    append_candidate.template operator()<lanes, 4>("batch_dorn6",
                                                   poly::dorn<6>);
  }

  return rows;
}

template <int N>
[[nodiscard]] auto probe_complex(std::span<std::complex<double> const> zs,
                                 std::span<std::complex<double>> out,
                                 std::span<double const> real,
                                 std::span<double const> imag,
                                 std::span<double> out_real,
                                 std::span<double> out_imag, int reps) {
  auto const p = dev::iota_poly<double, N>(0.001, 0.001);
  auto const evaluations = static_cast<std::int64_t>(zs.size()) * reps;
  using complex_value = std::complex<double>;
  using polynomial_type = poly::polynomial_t<double, N>;
  using aos_selection =
      poly::detail::selected_batch_t<polynomial_type, complex_value>;
  static_assert(std::is_same_v<typename aos_selection::algorithm_type,
                               poly::algorithm::knuth_t>);
  using split_selection = poly::detail::selected_batch_t<
      polynomial_type, polygnition::split_complex<double>>;
  do_not_optimize(complex_scalar_knuth_loop(p, zs, 1));
  do_not_optimize(complex_batch_knuth_loop(p, zs, out, 1));
  do_not_optimize(complex_batch_knuth_split_loop(p, real, imag, out_real,
                                                 out_imag, 1));
  constexpr auto native_lane_count =
      poly::detail::native_batch_lane_count<double>();

  return std::array{
      row_t{configured_profile_name(), "complex_scalar_knuth", N, 64, 1, 1,
            native_lane_count,
            measure([&] { return complex_scalar_knuth_loop(p, zs, reps); },
                    evaluations)},
      row_t{configured_profile_name(), "complex_batch_knuth_aos", N, 64,
            aos_selection::lanes, aos_selection::unroll, native_lane_count,
            measure([&] { return complex_batch_knuth_loop(p, zs, out, reps); },
                    evaluations)},
      row_t{configured_profile_name(), "complex_batch_knuth_split", N, 64,
            split_selection::lanes, split_selection::unroll, native_lane_count,
            measure([&] {
              return complex_batch_knuth_split_loop(p, real, imag, out_real,
                                                    out_imag, reps);
            },
                    evaluations)},
  };
}
} // namespace

int main() {
  auto xs = std::vector<double>(8192);
  auto out = std::vector<double>(xs.size());
  auto xs_float = std::vector<float>(xs.size());
  auto out_float = std::vector<float>(xs.size());
  auto zs = std::vector<std::complex<double>>(xs.size());
  auto complex_out = std::vector<std::complex<double>>(xs.size());
  auto imag = std::vector<double>(xs.size());
  auto split_out_real = std::vector<double>(xs.size());
  auto split_out_imag = std::vector<double>(xs.size());
  for (auto i = std::size_t{}; i < xs.size(); ++i) {
    xs[i] = 0.999 + static_cast<double>(i % 257U) * 1e-6;
    imag[i] = -std::sin(xs[i]);
    xs[i] = std::cos(xs[i]);
    xs_float[i] = static_cast<float>(xs[i]);
    zs[i] = std::complex<double>{xs[i], imag[i]};
  }

  auto constexpr reps = 32;
  std::puts("profile,mode,degree,element_bits,lanes,unroll,native_lane_count,"
            "ns_per_eval,eval_per_second");
  auto const print = [](auto const &rows) {
    for (auto const &row : rows) {
      std::printf("%.*s,%.*s,%d,%d,%d,%d,%d,%.9f,%.3f\n",
                  static_cast<int>(row.profile.size()), row.profile.data(),
                  static_cast<int>(row.mode.size()), row.mode.data(), row.degree,
                  row.element_bits, row.lanes, row.unroll,
                  row.native_lane_count, row.ns_per_eval,
                  1e9 / row.ns_per_eval);
    }
  };
  if constexpr (POLYGNITION_FULL_BATCH_THROUGHPUT_SWEEP != 0) {
    print(probe<4, float>(xs_float, out_float, reps));
    print(probe<12, float>(xs_float, out_float, reps));
    print(probe<20, float>(xs_float, out_float, reps));
    print(probe<32, float>(xs_float, out_float, reps));
    print(probe<48, float>(xs_float, out_float, reps));
    print(probe<80, float>(xs_float, out_float, reps));
    print(probe<4, double>(xs, out, reps));
    print(probe<12, double>(xs, out, reps));
    print(probe<20, double>(xs, out, reps));
    print(probe<32, double>(xs, out, reps));
    print(probe<48, double>(xs, out, reps));
    print(probe<80, double>(xs, out, reps));
    print(probe_complex<12>(zs, complex_out, xs, imag, split_out_real,
                            split_out_imag, reps));
    print(probe_complex<32>(zs, complex_out, xs, imag, split_out_real,
                            split_out_imag, reps));
  } else {
    print(probe<12, float>(xs_float, out_float, reps));
    print(probe<32, double>(xs, out, reps));
    print(probe_complex<12>(zs, complex_out, xs, imag, split_out_real,
                            split_out_imag, reps));
  }
}
