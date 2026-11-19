// Run the financial validation example before interpreting these timings.
#include "../examples/option_stress.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <span>
#include <string_view>
#include <vector>

namespace finance = option_stress;
namespace poly = polygnition::polynomial;
using stopwatch = std::chrono::steady_clock;

namespace {
// Make every completed output visible to the optimizer. The checksum is outside
// the timed region; no volatile stores or scalar function calls in the hot loop.
void observe(std::span<double const> values) {
#if defined(__GNUC__) || defined(__clang__)
  asm volatile("" : : "g"(values.data()) : "memory");
#else
  static volatile double sink;
  sink = std::accumulate(values.begin(), values.end(), 0.0);
#endif
}

auto seconds(auto &&work, std::size_t repeats) -> double {
  auto const start = stopwatch::now();
  for (std::size_t r = 0; r < repeats; ++r)
    work();
  return std::chrono::duration<double>(stopwatch::now() - start).count();
}

// Ordinary C++ baseline on exactly the same 29 stored coefficients. Deliberately
// permit compiler auto-vectorization, as for a normal optimized application.
void manual_horner(auto const &p, std::span<double const> xs, std::span<double> ys) {
  for (std::size_t i = 0; i < xs.size(); ++i) {
    auto value = p[0];
    for (std::size_t j = 1; j < p.size(); ++j)
      value = value * xs[i] + p[j];
    ys[i] = value;
  }
}
} // namespace

int main() try {
  constexpr std::size_t scenarios = 65537; // SIMD tail as well as full blocks
  constexpr std::size_t rounds = 7;
  auto const book = finance::make_book();
  auto const setup_start = stopwatch::now();
  auto const model = finance::build_model(book);
  auto const path = model.pnl(finance::x_path, finance::y_path);
  auto const fast = poly::prepare(poly::automatic, path,
                                  poly::for_throughput_argument<double>);
  auto const setup_seconds = std::chrono::duration<double>(stopwatch::now() - setup_start).count();
  auto const horner = poly::prepare(poly::horner, path);
  auto const base = finance::price_book(book, 100.0, 0.25, model.hedge_shares);

  std::vector<double> xs(scenarios);
  for (std::size_t i = 0; i < scenarios; ++i) {
    // Permuted, deterministic coverage, shared by all methods; generation and
    // domain checks are paid once, outside all valuation timings.
    xs[i] = -1.0 + 2.0 * double((i * 48271) % scenarios) / double(scenarios - 1);
    finance::check_severity(xs[i]);
  }
  std::array<std::vector<double>, 5> outputs;
  for (auto &out : outputs)
    out.resize(scenarios);
  std::array<std::string_view, 5> names{
      "black_scholes_book", "aggregated_surface", "manual_composed_horner",
      "library_batch_horner", "library_batch_automatic"};
  std::array<std::function<void()>, 5> methods{
      [&] {
        for (std::size_t i = 0; i < scenarios; ++i)
          outputs[0][i] = finance::price_book(book, finance::spot(finance::x_path(xs[i])),
              finance::volatility(finance::y_path(xs[i])), model.hedge_shares) - base;
      },
      [&] {
        for (std::size_t i = 0; i < scenarios; ++i)
          outputs[1][i] = model.pnl(finance::x_path(xs[i]), finance::y_path(xs[i]));
      },
      [&] { manual_horner(path, xs, outputs[2]); },
      [&] { (void)horner(poly::batch_input(xs), poly::batch_output(outputs[3])); },
      [&] { (void)fast(poly::batch_input(xs), poly::batch_output(outputs[4])); }};

  // Warm every path, then check every timed scenario. Pricing error and algebraic
  // agreement are separate acceptance tests. Performance never gates success.
  for (auto const &method : methods)
    method();
  for (std::size_t k = 1; k < methods.size(); ++k) {
    double worst{};
    for (std::size_t i = 0; i < scenarios; ++i) {
      if (!std::isfinite(outputs[k][i]) || !std::isfinite(outputs[0][i]))
        throw std::runtime_error("non-finite benchmark result");
      worst = std::max(worst, std::abs(outputs[k][i] - outputs[0][i]));
      if (std::abs(outputs[k][i] - outputs[1][i]) > 1e-6)
        throw std::runtime_error("benchmark polynomial methods disagree");
    }
    if (worst > 0.01)
      throw std::runtime_error("benchmark P&L error exceeds one cent");
  }

  // Independently calibrate each method to >=30 ms and rotate measurement order
  // across seven rounds. All methods include writes to the same-sized buffers.
  std::array<std::size_t, 5> repeats{};
  for (std::size_t k = 0; k < methods.size(); ++k) {
    repeats[k] = 1;
    while (seconds([&] { methods[k](); observe(outputs[k]); }, repeats[k]) < 0.03)
      repeats[k] *= 2;
  }
  std::array<std::array<double, rounds>, 5> samples{};
  for (std::size_t round = 0; round < rounds; ++round) {
    for (std::size_t offset = 0; offset < methods.size(); ++offset) {
      auto const k = (round + offset) % methods.size();
      samples[k][round] = seconds([&] { methods[k](); observe(outputs[k]); }, repeats[k]) /
                          double(repeats[k] * scenarios) * 1e9;
    }
  }

  using plan = typename decltype(fast)::plan_type;
  using algorithm = typename decltype(fast)::algorithm_type;
  std::cout << "compiler=" << __VERSION__
            << ",profile=" << static_cast<unsigned>(polygnition::target::configured)
            << ",degree=" << decltype(path)::degree << ",coefficient_bytes=" << sizeof(path)
            << ",lanes=" << plan::lanes << ",unroll=" << plan::unroll
            << ",automatic_is_horner=" << std::is_same_v<algorithm, poly::algorithm::horner_t>
            << ",reference_mantissa_bits=" << std::numeric_limits<long double>::digits
            << ",scenarios=" << scenarios << ",rounds=" << rounds << '\n';
  std::cout << std::fixed << std::setprecision(3)
            << "fit_and_compile_ms=" << setup_seconds * 1000 << '\n'
            << "method,median_ns_per_scenario,min_ns,max_ns,million_scenarios_per_second,checksum\n";
  for (std::size_t k = 0; k < methods.size(); ++k) {
    std::sort(samples[k].begin(), samples[k].end());
    auto const median = samples[k][rounds / 2];
    std::cout << names[k] << ',' << median << ',' << samples[k].front() << ','
              << samples[k].back() << ',' << 1000.0 / median << ','
              << std::accumulate(outputs[k].begin(), outputs[k].end(), 0.0) << '\n';
  }
  auto const saved_ns = samples[0][rounds / 2] - samples[4][rounds / 2];
  if (saved_ns > 0)
    std::cout << "fit_and_compile_amortizes_after_scenarios="
              << std::ceil(setup_seconds * 1e9 / saved_ns) << '\n';
  return EXIT_SUCCESS;
} catch (std::exception const &e) {
  std::cerr << "option stress benchmark failed: " << e.what() << '\n';
  return EXIT_FAILURE;
}
