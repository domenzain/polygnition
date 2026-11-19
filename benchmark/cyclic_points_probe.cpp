#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <polygnition/cyclic.hpp>
#include <polygnition/prepared.hpp>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace poly = polygnition::polynomial;
constexpr std::size_t groups = 128;
constexpr std::size_t repeats = 7;
bool validate_only = false;
constexpr std::array names{"independent_horner", "independent_automatic",
                           "automatic_batch", "unit_circle_batch", "cyclic"};

template <typename T> void observe(T const &value) {
#if defined(__GNUC__) || defined(__clang__)
  asm volatile("" : : "g"(value) : "memory");
#endif
}
std::uint64_t random_bits(std::uint64_t &state) {
  state += 0x9e3779b97f4a7c15ULL;
  auto z = state;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}
double uniform(std::uint64_t &state) {
  return double(random_bits(state) >> 11) / 9007199254740992.0;
}

template <typename Prepared, typename C>
[[gnu::noinline]] void independent(Prepared const &prepared,
                                   std::span<C const> points,
                                   std::span<C> output) {
  for (std::size_t i = 0; i < points.size(); ++i)
    output[i] = prepared(points[i]);
  observe(output.data());
}
template <typename Prepared, typename C>
[[gnu::noinline]] void batched(Prepared const &prepared,
                               std::span<C const> points, std::span<C> output) {
  (void)prepared(poly::batch_input(points), poly::batch_output(output));
  observe(output.data());
}
template <std::size_t Count, typename P, typename Plan, typename C>
[[gnu::noinline]] void cyclic(P const &p, Plan const &plan,
                              std::span<C const> bases, std::span<C> output) {
  for (std::size_t i = 0; i < bases.size(); ++i) {
    auto const values = plan(p, bases[i]);
    std::copy(values.begin(), values.end(), output.begin() + i * Count);
  }
  observe(output.data());
}

template <typename P, typename Plan, typename C>
[[gnu::noinline]] void root_grid(P const &p, Plan const &plan,
                                 std::span<C> output) {
  auto const values = plan(p); // Known origin one keeps residue sums real.
  std::copy(values.begin(), values.end(), output.begin());
  observe(output.data()); // Every timed call must still read the coefficients.
}

template <typename P, typename C>
auto reference(P const &p, C point) -> std::complex<long double> {
  auto power = std::complex<long double>{1};
  auto value = std::complex<long double>{};
  auto const z = std::complex<long double>{point};
  for (int d = 0; d <= P::degree; ++d) {
    value += static_cast<long double>(p.coeff(d)) * power;
    power *= z;
  }
  return value;
}

template <typename T, int Degree, std::size_t Count>
void measure(std::uint64_t seed, bool on_circle, bool canonical_grid = false) {
  using C = std::complex<T>;
  auto state = seed ^ (std::uint64_t(Degree) << 17);
  poly::polynomial_t<T, Degree> p{};
  for (auto &coefficient : p)
    coefficient = static_cast<T>(uniform(state) - 0.5);
  auto const plan = poly::prepare_cyclic_points<Count, T>();
  auto const horner = poly::prepare(poly::horner, p);
  auto const automatic =
      poly::prepare(poly::automatic, p, poly::for_argument<C>);
  auto const batch =
      poly::prepare(poly::automatic, p, poly::for_throughput_argument<C>);
  auto const unit_circle = poly::prepare(poly::knuth_unit_circle, p);
  auto const orbit_count = canonical_grid ? std::size_t{1} : groups;
  std::array<C, groups> bases{};
  std::vector<C> points(orbit_count * Count), output(points.size());
  for (std::size_t i = 0; i < orbit_count; ++i) {
    auto const angle = 2 * std::numbers::pi * uniform(state);
    auto const radius = on_circle ? 1.0 : 0.25 + 0.65 * uniform(state);
    bases[i] = canonical_grid ? C{1, 0}
                              : C{static_cast<T>(radius * std::cos(angle)),
                                  static_cast<T>(radius * std::sin(angle))};
    for (std::size_t k = 0; k < Count; ++k)
      points[i * Count + k] = bases[i] * plan.roots()[k];
  }
  auto const inputs = std::span<C const>{points};
  auto const outputs = std::span<C>{output};
  auto const base_inputs = std::span<C const>{bases}.first(orbit_count);
  auto const invoke = [&](int method) {
    switch (method) {
    case 0:
      independent(horner, inputs, outputs);
      break;
    case 1:
      independent(automatic, inputs, outputs);
      break;
    case 2:
      batched(batch, inputs, outputs);
      break;
    case 3:
      batched(unit_circle, inputs, outputs);
      break;
    case 4:
      if (canonical_grid)
        root_grid(p, plan, outputs);
      else
        cyclic<Count>(p, plan, base_inputs, outputs);
      break;
    }
  };
  auto const method_count = on_circle ? 5 : 4;
  auto const method_at = [&](int index) {
    return !on_circle && index == 3 ? 4 : index;
  };
  std::array<long double, 5> errors{};
  // Validate every output outside timing, using an independent power sum at
  // the actual rounded point. This includes the rounded root-identity error.
  std::vector<std::complex<long double>> expected(points.size());
  for (std::size_t i = 0; i < points.size(); ++i)
    expected[i] = reference(p, points[i]);
  for (int j = 0; j < method_count; ++j) {
    auto const method = method_at(j);
    invoke(method); // Also warm each path before timing.
    for (std::size_t i = 0; i < output.size(); ++i) {
      auto const error =
          std::abs(std::complex<long double>{output[i]} - expected[i]);
      auto const tolerance = 256 * std::numeric_limits<T>::epsilon() *
                             (Degree + 1) * (1 + std::abs(expected[i]));
      if (!std::isfinite(error) || error > tolerance) {
        std::cerr << std::setprecision(std::numeric_limits<T>::max_digits10)
                  << "reference check: type="
                  << (std::same_as<T, float> ? "float" : "double")
                  << " degree=" << Degree << " count=" << Count
                  << " unit_circle=" << on_circle
                  << " canonical_grid=" << canonical_grid
                  << " method=" << names[method] << " index=" << i
                  << " point=" << points[i] << " result=" << output[i]
                  << " expected=" << expected[i] << " error=" << error
                  << " tolerance=" << tolerance << '\n';
        throw std::runtime_error{
            "cyclic probe failed independent reference check"};
      }
      errors[method] = std::max(errors[method], error);
    }
  }
  if (validate_only)
    return;
  auto const calls = std::max<std::size_t>(1, 65536 / points.size());
  std::array<std::array<double, repeats>, 5> times{};
  std::array<long double, 5> checksums{};
  // Rotate which method runs first in each repeat to reduce order bias.
  for (std::size_t r = 0; r < repeats; ++r) {
    for (int j = 0; j < method_count; ++j) {
      auto const method = method_at((j + r) % method_count);
      auto const start = std::chrono::steady_clock::now();
      for (std::size_t call = 0; call < calls; ++call)
        invoke(method);
      auto const stop = std::chrono::steady_clock::now();
      times[method][r] =
          std::chrono::duration<double, std::nano>(stop - start).count() /
          (calls * points.size());
      for (auto const value : output)
        checksums[method] += value.real() + value.imag();
      observe(checksums[method]);
    }
  }
  long double root_residual{};
  for (auto const root : plan.roots()) {
    auto power = std::complex<long double>{1};
    for (std::size_t k = 0; k < Count; ++k)
      power *= std::complex<long double>{root};
    root_residual =
        std::max(root_residual, std::abs(power - std::complex<long double>{1}));
  }
  for (int j = 0; j < method_count; ++j) {
    auto const method = method_at(j);
    std::ranges::sort(times[method]);
    std::cout << (std::same_as<T, float> ? "float" : "double") << ','
              << (canonical_grid ? "roots_of_unity"
                  : on_circle    ? "unit_circle"
                                 : "interior_circles")
              << ',' << Degree << ',' << Count << ',' << names[method] << ','
              << times[method][repeats / 2] << ',' << times[method].front()
              << ',' << times[method].back() << ',' << errors[method] << ','
              << root_residual << ',' << sizeof(plan) << ',' << orbit_count
              << ',' << calls << ',' << repeats << ',' << seed << ','
              << checksums[method] << '\n';
  }
}

template <typename T, int Degree> void sizes(std::uint64_t seed) {
  for (bool on_circle : {false, true}) {
    measure<T, Degree, 2>(seed, on_circle);
    measure<T, Degree, 3>(seed, on_circle);
    measure<T, Degree, 4>(seed, on_circle);
    measure<T, Degree, 8>(seed, on_circle);
    measure<T, Degree, 16>(seed, on_circle);
    measure<T, Degree, 32>(seed, on_circle);
  }
  measure<T, Degree, 2>(seed, true, true);
  measure<T, Degree, 3>(seed, true, true);
  measure<T, Degree, 4>(seed, true, true);
  measure<T, Degree, 8>(seed, true, true);
  measure<T, Degree, 16>(seed, true, true);
  measure<T, Degree, 32>(seed, true, true);
}
int main(int argc, char **argv) {
  validate_only = argc > 1 && std::string_view{argv[1]} == "--check-only";
  int const seed_argument = validate_only ? 2 : 1;
  auto const seed = argc > seed_argument
                        ? std::strtoull(argv[seed_argument], nullptr, 10)
                        : 5573589319906701683ULL;
  std::cout
      << std::setprecision(14) << "# compiler=" << __VERSION__ << '\n'
      << "# target_profile="
      << static_cast<unsigned>(polygnition::target::configured) << '\n'
      << "# 128 varying cyclic orbits per call, or one canonical root grid; "
         "target 65536 points per timed "
         "sample; 7 rotated-order repeats\n"
      << "# preparation, root generation, point materialization, "
         "references and output reduction excluded\n"
      << "# every output checked against an independent long-double "
         "power sum at its rounded point\n"
      << "# coefficient stream is the same across types, rounded to "
         "float or double\n"
      << "type,domain,degree,points,method,median_ns_per_point,min_ns_"
         "per_point,max_ns_per_point,max_abs_error,root_identity_"
         "residual,plan_bytes,groups,calls,repeats,seed,checksum\n";
  sizes<float, 8>(seed);
  sizes<float, 32>(seed);
  sizes<float, 128>(seed);
  sizes<float, 256>(seed);
  sizes<double, 8>(seed);
  sizes<double, 32>(seed);
  sizes<double, 128>(seed);
  sizes<double, 256>(seed);
  if (validate_only)
    std::cout << "# all reference checks passed; no timing requested\n";
}
