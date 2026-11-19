#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <polygnition/prepared.hpp>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

// This probe intentionally uses only the public polygnition API.  It is a
// small, reproducible data generator for performance plots; it is not a
// portable tuning claim.  The CMake benchmark target supplies the normal
// project optimization and target options.

namespace poly = polygnition::polynomial;

namespace {

constexpr std::uint64_t kSeed = 0x4d595df4d0f33173ULL;
constexpr std::size_t kInputCount = 4096;
constexpr int kRepeatCount = 7;
constexpr int kDefaultBatchCallsPerRepeat = 128;
constexpr std::size_t kSpotcheckCount = 64;
constexpr double kPi = 3.141592653589793238462643383279502884;

#ifndef POLYGNITION_TOOLBOX_COMPILE_SMOKE
#define POLYGNITION_TOOLBOX_COMPILE_SMOKE 0
#endif

template <typename T> struct complex_traits : std::false_type {};

template <typename T> struct complex_traits<std::complex<T>> : std::true_type {
  using scalar_type = T;
};

template <typename T>
inline constexpr bool complex_value =
    complex_traits<std::remove_cvref_t<T>>::value;

template <typename T> struct scalar_type {
  using type = std::remove_cvref_t<T>;
};

template <typename T> struct scalar_type<std::complex<T>> {
  using type = T;
};

template <typename T>
using scalar_type_t = typename scalar_type<std::remove_cvref_t<T>>::type;

[[nodiscard]] constexpr auto splitmix64(std::uint64_t &state) noexcept
    -> std::uint64_t {
  state += 0x9e3779b97f4a7c15ULL;
  auto z = state;
  z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31U);
}

[[nodiscard]] auto unit_random(std::uint64_t &state) -> long double {
  // The upper 53 bits make coefficient/input generation independent of the
  // host's distribution library and stable across standard library versions.
  auto const bits = splitmix64(state) >> 11U;
  return static_cast<long double>(bits) /
         static_cast<long double>(std::uint64_t{1} << 53U);
}

template <typename T> inline void do_not_optimize(T const &value) {
#if defined(__GNUC__) || defined(__clang__)
  asm volatile("" : : "g"(value) : "memory");
#else
  (void)value;
#endif
}

inline void compiler_barrier() {
#if defined(__GNUC__) || defined(__clang__)
  asm volatile("" ::: "memory");
#endif
}

template <typename T>
[[nodiscard]] auto magnitude_for_checksum(T const &value) -> long double {
  if constexpr (complex_value<T>) {
    return static_cast<long double>(value.real()) +
           static_cast<long double>(value.imag());
  } else {
    return static_cast<long double>(value);
  }
}

template <typename T>
[[nodiscard]] auto scalar_abs(T const &value) -> long double {
  using std::abs;
  return static_cast<long double>(abs(value));
}

template <typename T> [[nodiscard]] auto type_name() -> std::string_view {
  if constexpr (std::same_as<std::remove_cvref_t<T>, float>) {
    return "float";
  } else if constexpr (std::same_as<std::remove_cvref_t<T>, double>) {
    return "double";
  } else if constexpr (std::same_as<std::remove_cvref_t<T>,
                                    std::complex<float>>) {
    return "complex_float";
  } else if constexpr (std::same_as<std::remove_cvref_t<T>,
                                    std::complex<double>>) {
    return "complex_double";
  } else {
    return "unknown";
  }
}

template <typename T> [[nodiscard]] consteval auto width_bits() -> int {
  return static_cast<int>(sizeof(T) * 8U);
}

template <typename C, int N>
[[nodiscard]] auto make_polynomial(std::uint64_t seed)
    -> poly::polynomial_t<C, N> {
  auto p = poly::polynomial_t<C, N>{};
  std::uint64_t state = seed ^ (static_cast<std::uint64_t>(N) * 0x632be59bd9b4e019ULL);
  for (auto &coefficient : p) {
    auto const centered = unit_random(state) - 0.5L;
    coefficient = static_cast<C>(centered);
  }
  return p;
}

template <typename X>
[[nodiscard]] auto make_inputs(std::uint64_t seed, std::string_view domain)
    -> std::vector<X> {
  auto values = std::vector<X>(kInputCount);
  std::uint64_t state = seed ^ 0x0761d6478bd642f5ULL;
  for (std::size_t i = 0; i < values.size(); ++i) {
    auto const random_angle =
        2.0L * static_cast<long double>(kPi) * unit_random(state);
    if constexpr (complex_value<X>) {
      auto radius = 1.0L;
      if (domain == "disk_interior") {
        radius = 0.12L + 0.70L * unit_random(state);
      }
      auto const real = radius * std::cos(random_angle);
      auto const imag = radius * std::sin(random_angle);
      using scalar = typename complex_traits<X>::scalar_type;
      values[i] = X{static_cast<scalar>(real), static_cast<scalar>(imag)};
    } else {
      // The scalar workload stays in the same bounded interior as the complex
      // workload while still varying every input in the batch.
      auto const value = 0.82L * std::sin(random_angle) +
                         0.03L * std::cos(3.0L * random_angle);
      values[i] = static_cast<X>(value);
    }
  }
  return values;
}

template <typename C, typename X, int N>
[[nodiscard]] auto reference_value(poly::polynomial_t<C, N> const &p,
                                   X const &x) -> std::complex<long double> {
  if constexpr (complex_value<X>) {
    auto const z = std::complex<long double>{
        static_cast<long double>(x.real()), static_cast<long double>(x.imag())};
    auto result = std::complex<long double>{};
    for (std::size_t i = 0; i < p.size(); ++i) {
      auto const exponent = N - static_cast<int>(i);
      result += static_cast<long double>(p[i]) *
                std::pow(z, static_cast<int>(exponent));
    }
    return result;
  } else {
    auto result = static_cast<long double>(0.0L);
    auto const scalar_x = static_cast<long double>(x);
    for (std::size_t i = 0; i < p.size(); ++i) {
      auto const exponent = N - static_cast<int>(i);
      result += static_cast<long double>(p[i]) *
                std::pow(scalar_x, static_cast<int>(exponent));
    }
    return {result, 0.0L};
  }
}

template <typename X>
using prepared_batch_fn = void (*)(void const *, std::span<X const>,
                                   std::span<X>);

template <typename Prepared, typename X>
[[gnu::noinline]] void invoke_prepared(void const *opaque,
                                       std::span<X const> inputs,
                                       std::span<X> outputs) {
  auto const &prepared = *static_cast<Prepared const *>(opaque);
  auto const produced =
      prepared(poly::batch_input(inputs), poly::batch_output(outputs));
  do_not_optimize(produced.data());
  compiler_barrier();
}

template <typename C, typename X, int N> struct spotcheck_result {
  long double maximum{};
  bool within_scaled_tolerance{true};
};

template <typename C, typename X, int N>
[[nodiscard]] auto spotcheck(prepared_batch_fn<X> invoke, void const *prepared,
                             poly::polynomial_t<C, N> const &p,
                             std::span<X const> inputs, std::span<X> out)
    -> spotcheck_result<C, X, N> {
  invoke(prepared, inputs, out);
  auto const count = std::min(kSpotcheckCount, out.size());
  auto maximum = 0.0L;
  auto within_scaled_tolerance = true;
  for (std::size_t i = 0; i < count; ++i) {
    auto const expected = reference_value(p, inputs[i]);
    auto const got = [&] {
      if constexpr (complex_value<X>) {
        return std::complex<long double>{
            static_cast<long double>(out[i].real()),
            static_cast<long double>(out[i].imag())};
      } else {
        return std::complex<long double>{static_cast<long double>(out[i]),
                                         0.0L};
      }
    }();
    auto const error = scalar_abs(got - expected);
    if (!std::isfinite(error)) {
      maximum = std::numeric_limits<long double>::infinity();
      within_scaled_tolerance = false;
      continue;
    }
    maximum = std::max(maximum, error);
    auto constexpr scale_factor = 1024.0L;
    auto constexpr operation_scale = static_cast<long double>(N + 1);
    auto constexpr reference_epsilon = static_cast<long double>(
        std::numeric_limits<scalar_type_t<X>>::epsilon());
    auto const tolerance = scale_factor * operation_scale * reference_epsilon *
                           (1.0L + scalar_abs(expected));
    if (error > tolerance)
      within_scaled_tolerance = false;
  }
  return {.maximum = maximum,
          .within_scaled_tolerance = within_scaled_tolerance};
}

template <typename X>
[[nodiscard]] auto consume_outputs(std::span<X const> outputs) -> long double {
  auto checksum = 0.0L;
  for (auto const &output : outputs) {
    checksum += magnitude_for_checksum(output);
  }
  return checksum;
}

struct measurements {
  double median{};
  double minimum{};
  double maximum{};
  double spread{};
  double checksum{};
};

template <typename X>
[[nodiscard]] auto
measure_prepared(prepared_batch_fn<X> invoke, void const *prepared,
                 std::span<X const> inputs, std::span<X> outputs,
                 int batches_per_repeat) -> measurements {
  // Preparation is deliberately outside this function and therefore outside
  // every timed sample.  Output reduction also happens after the stop time;
  // the compiler barrier makes the output stores part of the measured call.
  std::array<double, kRepeatCount> samples{};
  auto checksum = 0.0L;
  auto const evaluations =
      static_cast<double>(inputs.size()) * batches_per_repeat;
  // Warm up the prepared path before all seven measured samples.  This also
  // establishes the output shape and keeps first-touch/page faults out of the
  // timing samples.
  invoke(prepared, inputs, outputs);
  for (auto &sample : samples) {
    auto const start = std::chrono::steady_clock::now();
    for (auto batch = 0; batch < batches_per_repeat; ++batch) {
      invoke(prepared, inputs, outputs);
    }
    auto const stop = std::chrono::steady_clock::now();
    sample = std::chrono::duration<double, std::nano>(stop - start).count() /
             evaluations;
    checksum += consume_outputs(std::span<X const>{outputs});
    do_not_optimize(checksum);
  }
  auto ordered = samples;
  std::ranges::sort(ordered);
  auto const median = ordered[kRepeatCount / 2];
  return {.median = median,
          .minimum = ordered.front(),
          .maximum = ordered.back(),
          .spread = ordered.back() - ordered.front(),
          .checksum = static_cast<double>(checksum)};
}

[[nodiscard]] auto compiler_name() -> std::string {
#if defined(__clang__)
  return std::string{"clang "} + __clang_version__;
#elif defined(__GNUC__)
  return std::string{"gcc "} + __VERSION__;
#else
  return "unknown";
#endif
}

[[nodiscard]] auto cpu_name() -> std::string {
#if defined(__APPLE__)
  // Avoid a platform dependency in the normal Linux build while still
  // reporting the useful host identifier on the project's macOS runner.
  std::size_t size = 0;
  if (sysctlbyname("machdep.cpu.brand_string", nullptr, &size, nullptr, 0) ==
      0) {
    auto result = std::string(size, '\0');
    if (sysctlbyname("machdep.cpu.brand_string", result.data(), &size, nullptr,
                     0) == 0) {
      if (!result.empty() && result.back() == '\0')
        result.pop_back();
      return result;
    }
  }
#elif defined(__linux__)
  auto file = std::ifstream{"/proc/cpuinfo"};
  auto line = std::string{};
  while (std::getline(file, line)) {
    constexpr std::string_view prefix = "model name\t: ";
    if (line.starts_with(prefix))
      return line.substr(prefix.size());
  }
#endif
  return "unknown";
}

[[nodiscard]] auto effective_flags() -> std::string {
  auto result = std::string{"std=c++23;optimized="};
#if defined(__OPTIMIZE__)
  result += "yes";
#else
  result += "no";
#endif
  result += ";fast_math=";
#if defined(__FAST_MATH__)
  result += "yes";
#else
  result += "no";
#endif
  result += ";ndebug=";
#if defined(NDEBUG)
  result += "yes";
#else
  result += "no";
#endif
  result += ";isa=";
#if defined(__AVX512F__)
  result += "avx512f";
#elif defined(__AVX2__)
  result += "avx2";
#elif defined(__AVX__)
  result += "avx";
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
  result += "neon";
#else
  result += "generic";
#endif
  return result;
}

template <typename C, typename X, int N, typename Prepared>
void emit_row(std::string_view domain, std::string_view algorithm,
              std::uint64_t seed, std::span<X const> inputs,
              std::span<X> outputs, poly::polynomial_t<C, N> const &p,
              Prepared const &prepared, int batches_per_repeat) {
  auto const invoke = &invoke_prepared<Prepared, X>;
  auto const check = spotcheck<C, X, N>(
      invoke, static_cast<void const *>(&prepared), p, inputs, outputs);
  auto const timing =
      measure_prepared<X>(invoke, static_cast<void const *>(&prepared), inputs,
                          outputs, batches_per_repeat);
  std::cout << "prepared_batch," << type_name<C>() << "," << type_name<X>()
            << "," << domain << "," << N << "," << algorithm << "," << seed
            << "," << '"' << "splitmix64_uniform[-0.5,0.5]" << '"' << ","
            << inputs.size() << "," << batches_per_repeat << "," << kRepeatCount
            << "," << width_bits<scalar_type_t<X>>() << "," << width_bits<C>()
            << "," << width_bits<scalar_type_t<X>>() << ","
            << std::setprecision(12) << timing.median << "," << timing.spread
            << "," << timing.minimum << "," << timing.maximum << ","
            << (1.0e9 / timing.median) << "," << timing.checksum << ","
            << static_cast<double>(check.maximum) << ","
            << (check.within_scaled_tolerance ? "ok" : "FAIL") << '\n';
}

template <typename C, typename X, int N, bool IncludeTreeAlgorithms>
void emit_degree(std::string_view domain, std::uint64_t seed,
                 int batches_per_repeat) {
  auto polynomial = make_polynomial<C, N>(seed);
  auto inputs =
      make_inputs<X>(seed ^ (static_cast<std::uint64_t>(N) << 17U), domain);
  auto outputs = std::vector<X>(inputs.size());
  auto const input_span = std::span<X const>{inputs};
  auto const output_span = std::span<X>{outputs};

  emit_row(domain, "horner", seed, input_span, output_span, polynomial,
           poly::prepare(poly::horner, polynomial), batches_per_repeat);
  emit_row(domain, "automatic", seed, input_span, output_span, polynomial,
           poly::prepare(poly::automatic, polynomial,
                         poly::for_throughput_argument<X>),
           batches_per_repeat);
  if constexpr (IncludeTreeAlgorithms) {
    emit_row(domain, "estrin", seed, input_span, output_span, polynomial,
             poly::prepare(poly::estrin, polynomial), batches_per_repeat);
    emit_row(domain, "dorn2", seed, input_span, output_span, polynomial,
             poly::prepare(poly::dorn<2>, polynomial), batches_per_repeat);
    emit_row(domain, "dorn4", seed, input_span, output_span, polynomial,
             poly::prepare(poly::dorn<4>, polynomial), batches_per_repeat);
  }

  if constexpr (complex_value<X>) {
    emit_row(domain, "knuth", seed, input_span, output_span, polynomial,
             poly::prepare(poly::knuth, polynomial), batches_per_repeat);
    if (domain == "unit_circle") {
      // This algorithm is emitted only for inputs generated on the unit
      // circle.  Do not silently benchmark its domain promise in the disk.
      emit_row(domain, "knuth_unit_circle", seed, input_span, output_span,
               polynomial, poly::prepare(poly::knuth_unit_circle, polynomial),
               batches_per_repeat);
    }
  }
}

template <typename C, int N>
void emit_real(std::uint64_t seed, int batches_per_repeat) {
  if constexpr (std::same_as<C, float>) {
    emit_degree<C, float, N, true>("real_interior", seed, batches_per_repeat);
  } else {
    emit_degree<C, double, N, true>("real_interior", seed, batches_per_repeat);
  }
}

template <typename C, int N>
void emit_complex(std::uint64_t seed, int batches_per_repeat) {
  // Estrin and Dorn are retained at the smallest and largest degrees to show
  // their complex behavior while keeping this compile-heavy matrix bounded.
  // Real rows keep the complete Horner/Estrin/Dorn family at every degree.
  constexpr auto include_tree = N == 2 || N == 128;
  emit_degree<C, std::complex<C>, N, include_tree>("disk_interior", seed,
                                                   batches_per_repeat);
  emit_degree<C, std::complex<C>, N, include_tree>("unit_circle", seed,
                                                   batches_per_repeat);
}

template <typename C>
void emit_all_degrees(std::uint64_t seed, int batches_per_repeat) {
  emit_real<C, 2>(seed, batches_per_repeat);
  emit_real<C, 4>(seed, batches_per_repeat);
  emit_real<C, 8>(seed, batches_per_repeat);
  emit_real<C, 16>(seed, batches_per_repeat);
  emit_real<C, 32>(seed, batches_per_repeat);
  emit_real<C, 64>(seed, batches_per_repeat);
  emit_real<C, 128>(seed, batches_per_repeat);
  emit_complex<C, 2>(seed, batches_per_repeat);
  emit_complex<C, 4>(seed, batches_per_repeat);
  emit_complex<C, 8>(seed, batches_per_repeat);
  emit_complex<C, 16>(seed, batches_per_repeat);
  emit_complex<C, 32>(seed, batches_per_repeat);
  emit_complex<C, 64>(seed, batches_per_repeat);
  emit_complex<C, 128>(seed, batches_per_repeat);
}

} // namespace

int main(int argc, char **argv) {
  auto batches_per_repeat = kDefaultBatchCallsPerRepeat;
  if (argc > 1 && std::string_view{argv[1]} == "--quick")
    batches_per_repeat = 1;
  if (argc > 1 && std::string_view{argv[1]} == "--medium")
    batches_per_repeat = 16;
  std::cout << "# polygnition toolbox landscape batch-throughput atlas\n";
  std::cout << "# compiler=" << compiler_name() << '\n';
  std::cout << "# cpu=" << cpu_name() << '\n';
  std::cout << "# flags=" << effective_flags() << '\n';
  std::cout << "# preparation=excluded from timed region\n";
  std::cout << "# complex_tree_algorithms=estrin,dorn2,dorn4 at degrees 2 and "
               "128; all degrees retain complex horner, automatic, knuth, "
               "and unit-circle knuth where valid\n";
  std::cout << "# timing=steady_clock; one 4096-element varying input buffer; "
            << batches_per_repeat
            << " prepared batch calls per repeat; 7 repeats; median and "
               "min-max spread\n";
  std::cout
      << "# reference=independent long-double power-sum spotcheck on first 64 "
         "outputs\n";
  std::cout
      << "# spotcheck_tolerance=1024*(degree+1)*epsilon*(1+abs(reference)); "
         "FAIL marks a nonfinite or over-tolerance result\n";
  std::cout << "workload,coefficient_type,argument_type,domain,degree,"
               "algorithm,seed,coefficient_generation,input_count,"
               "batches_per_repeat,repeats,element_width_bits,coefficient_bits,"
               "argument_bits,"
               "median_ns_per_eval,spread_ns_per_eval,min_ns_per_eval,"
               "max_ns_per_eval,evals_per_second,checksum,"
               "spotcheck_max_abs_error,spotcheck_status\n";
#if POLYGNITION_TOOLBOX_COMPILE_SMOKE
  emit_real<float, 2>(kSeed, batches_per_repeat);
  emit_complex<double, 128>(kSeed, batches_per_repeat);
#else
  emit_all_degrees<float>(kSeed, batches_per_repeat);
  emit_all_degrees<double>(kSeed, batches_per_repeat);
#endif
}
