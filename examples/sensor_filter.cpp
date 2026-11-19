// A causal sensor smoother, from its z-domain polynomial to a time trace.
//
// The filter is a cascade of two three-sample moving averages.  A causal FIR
// uses y[n] = sum_k h[k] x[n-k], so its transfer function is
// H(z) = sum_k h[k] z^k with z = exp(-i*omega).  polygnition stores powers in
// high-to-low order; the coefficient for tap k is therefore p.coeff(k), not
// p[k].

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numbers>
#include <polygnition/arithmetic.hpp>
#include <polygnition/geometric_sum.hpp>
#include <polygnition/prepared.hpp>
#include <polygnition/structured.hpp>
#include <polygnition/taylor.hpp>
#include <stdexcept>

namespace poly = polygnition::polynomial;
namespace {
constexpr auto boxcar = poly::literal<1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0>();
// Convolution of two boxcars: [1, 2, 3, 2, 1] / 9.
constexpr auto smoother = boxcar * boxcar;
constexpr auto even_poly = poly::residue_coefficients<2, 0>(smoother);
constexpr auto odd_poly = poly::residue_coefficients<2, 1>(smoother);
static_assert(poly::same_polynomial(
    smoother,
    poly::literal<1.0 / 9.0, 2.0 / 9.0, 3.0 / 9.0, 2.0 / 9.0, 1.0 / 9.0>()));
constexpr std::size_t signal_size = 96;
// 192 intervals include pi/3 (a zero of H(-z)) and 2*pi/3 (a zero of H(z)).
// Group delay is intentionally undefined where H(z) vanishes.
constexpr std::size_t frequency_size = 193;
constexpr std::size_t filter_taps = 5;
using samples = std::array<double, signal_size>;
using spectrum = std::array<double, frequency_size>;

struct sweep_result {
  spectrum omega{};
  spectrum gain_db{};
  spectrum phase{};
  spectrum group_delay{};
  spectrum moving_average_gain_db{};
  spectrum alias_gain_db{};
};
[[nodiscard]] auto db(double const magnitude) -> double {
  constexpr auto floor = 1.0e-15;
  return 20.0 * std::log10(std::max(magnitude, floor));
}

[[nodiscard]] auto max_abs_delta(samples const &lhs, samples const &rhs)
    -> double {
  auto worst = 0.0;
  for (auto i = std::size_t{}; i < lhs.size(); ++i)
    worst = std::max(worst, std::abs(lhs[i] - rhs[i]));
  return worst;
}

[[nodiscard]] auto rms(samples const &values) -> double {
  auto sum = 0.0;
  for (auto const value : values)
    sum += value * value;
  return std::sqrt(sum / static_cast<double>(values.size()));
}
[[nodiscard]] auto make_clean_signal() -> samples {
  auto values = samples{};
  for (auto n = std::size_t{}; n < values.size(); ++n) {
    auto const t = static_cast<double>(n);
    auto const slow = 0.45 * std::sin(0.075 * t);
    auto const ripple = 0.12 * std::cos(0.31 * t);
    auto const transient = n >= 38 && n <= 44
                               ? 1.0 - 0.18 * std::abs(static_cast<int>(n) - 41)
                               : 0.0;
    values[n] = slow + ripple + transient;
  }
  return values;
}
[[nodiscard]] auto make_noisy_signal(samples const &clean) -> samples {
  auto values = clean;
  auto state = std::uint32_t{0x13579bdf};
  for (auto &value : values) {
    state = state * std::uint32_t{1664525} + std::uint32_t{1013904223};
    value += 0.10 * (static_cast<double>(state >> 8) / 16777216.0 - 0.5);
  }
  return values;
}
// Independent tap spelling used by the time-domain check.
constexpr auto direct_taps = std::array<double, filter_taps>{
    1.0 / 9.0, 2.0 / 9.0, 3.0 / 9.0, 2.0 / 9.0, 1.0 / 9.0};
[[nodiscard]] auto direct_convolution(samples const &input) -> samples {
  auto output = samples{};
  for (auto n = std::size_t{}; n < input.size(); ++n)
    for (auto k = std::size_t{}; k < direct_taps.size(); ++k)
      if (n >= k)
        output[n] += direct_taps[k] * input[n - k];
  return output;
}
[[nodiscard]] auto streaming_convolution(samples const &input) -> samples {
  auto output = samples{};
  auto history = std::array<double, filter_taps>{};
  for (auto n = std::size_t{}; n < input.size(); ++n) {
    for (auto k = history.size() - 1; k > 0; --k)
      history[k] = history[k - 1];
    history[0] = input[n];
    for (auto k = std::size_t{}; k < history.size(); ++k)
      output[n] += smoother.coeff(static_cast<int>(k)) * history[k];
  }
  return output;
}
[[nodiscard]] auto direct_response(std::complex<long double> const z)
    -> std::complex<long double> {
  auto power = std::complex<long double>{1.0L};
  auto value = std::complex<long double>{};
  // Independent power sum of the stored coefficients, matching the object
  // covered by error_bound. The separate time-domain check uses direct_taps.
  for (auto k = std::size_t{}; k < filter_taps; ++k) {
    value +=
        static_cast<long double>(smoother.coeff(static_cast<int>(k))) * power;
    power *= z;
  }
  return value;
}
[[nodiscard]] auto make_sweep(double &max_reference_error,
                              double &max_horner_error,
                              double &max_polyphase_error,
                              double &max_baseline_error,
                              double &max_unit_norm_error) -> sweep_result {
  auto result = sweep_result{};
  auto real = spectrum{}, imag = spectrum{};
  auto response_real = spectrum{}, response_imag = spectrum{};
  auto const prepared = poly::prepare(poly::knuth_unit_circle, smoother);

  for (auto i = std::size_t{}; i < frequency_size; ++i) {
    auto const omega = std::numbers::pi * static_cast<double>(i) /
                       static_cast<double>(frequency_size - 1);
    result.omega[i] = omega;
    real[i] = std::cos(omega), imag[i] = -std::sin(omega);
  }
  (void)prepared(poly::split_complex_input(real, imag),
                 poly::split_complex_output(response_real, response_imag));

  auto const horner_bound = poly::error_bound(
      poly::horner, smoother, polygnition::split_complex<double>{1.0, 1.0});
  for (auto i = std::size_t{}; i < frequency_size; ++i) {
    auto const z = std::complex<double>{real[i], imag[i]};
    auto const response =
        std::complex<double>{response_real[i], response_imag[i]};
    auto const rounded_z = std::complex<long double>{
        static_cast<long double>(real[i]), static_cast<long double>(imag[i])};
    auto const reference = direct_response(rounded_z);
    auto const norm_error =
        std::abs(rounded_z.real() * rounded_z.real() +
                 rounded_z.imag() * rounded_z.imag() - 1.0L);
    max_unit_norm_error =
        std::max(max_unit_norm_error, static_cast<double>(norm_error));
    auto const reference_error =
        std::abs(std::complex<long double>{response.real(), response.imag()} -
                 reference);
    max_reference_error =
        std::max(max_reference_error, static_cast<double>(reference_error));
    if (reference_error > 5.0e-12L)
      throw std::runtime_error{"unit-circle response drifted from direct sum"};

    auto const horner = poly::evaluate(poly::horner, smoother, z);
    auto const horner_error = std::abs(
        std::complex<long double>{horner.real(), horner.imag()} - reference);
    max_horner_error =
        std::max(max_horner_error, static_cast<double>(horner_error));
    if (horner_error > static_cast<long double>(horner_bound) +
                           64.0L * std::numeric_limits<long double>::epsilon())
      throw std::runtime_error{"ordinary Horner error exceeded its bound"};

    auto const baseline = poly::geometric_sum<3>(z) / 3.0;
    auto const baseline_reference = poly::evaluate(poly::horner, boxcar, z);
    auto const baseline_error = std::abs(baseline - baseline_reference);
    max_baseline_error = std::max(max_baseline_error, baseline_error);
    if (baseline_error > 2.0e-14)
      throw std::runtime_error{"geometric moving-average baseline mismatch"};

    result.gain_db[i] = db(std::abs(response));
    result.phase[i] = std::arg(response);
    result.moving_average_gain_db[i] = db(std::abs(baseline));

    auto const derivative_argument = poly::dual<std::complex<double>>{
        std::complex<double>{-std::sin(result.omega[i]),
                             -std::cos(result.omega[i])},
        z};
    auto const response_jet =
        poly::evaluate(poly::horner, smoother, derivative_argument);
    auto const value = response_jet.derivative<0>();
    if (std::abs(value) > 1.0e-10) {
      result.group_delay[i] = -std::imag(response_jet.derivative<1>() / value);
      // Symmetric five-tap FIR: linear phase and delay (5-1)/2 off its zeros.
      if (!std::isfinite(result.group_delay[i]) ||
          std::abs(result.group_delay[i] - 2.0) > 1.0e-8)
        throw std::runtime_error{"dual group delay differs from linear phase"};
    } else {
      result.group_delay[i] = std::numeric_limits<double>::quiet_NaN();
    }

    auto const opposite = poly::evaluate_opposite_points(smoother, z);
    result.alias_gain_db[i] = db(std::abs(opposite.second));
    if (std::abs(std::complex<long double>{opposite.second.real(),
                                           opposite.second.imag()} -
                 direct_response(-rounded_z)) > 2.0e-13L)
      throw std::runtime_error{"opposite-point alias response mismatch"};
    auto const phase_reconstruction =
        poly::evaluate(poly::horner, even_poly, z * z) +
        z * poly::evaluate(poly::horner, odd_poly, z * z);
    auto const polyphase_error = std::abs(phase_reconstruction - response);
    max_polyphase_error = std::max(max_polyphase_error, polyphase_error);
    if (polyphase_error > 2.0e-13)
      throw std::runtime_error{"even/odd polyphase reconstruction failed"};
  }
  return result;
}
[[nodiscard]] auto write_outputs(std::filesystem::path const &directory,
                                 sweep_result const &sweep,
                                 samples const &clean, samples const &noisy,
                                 samples const &filtered,
                                 samples const &ideal_delayed) -> bool {
  std::error_code error;
  std::filesystem::create_directories(directory, error);
  if (error) {
    std::cerr << "cannot create output directory: " << error.message() << '\n';
    return false;
  }
  auto signal_file = std::ofstream{directory / "signal.csv"};
  auto frequency_file = std::ofstream{directory / "frequency.csv"};
  if (!signal_file || !frequency_file) {
    std::cerr << "cannot open CSV files in " << directory << '\n';
    return false;
  }
  signal_file << "sample,clean,noisy,filtered,ideal_delayed\n";
  signal_file << std::setprecision(17);
  for (auto i = std::size_t{}; i < signal_size; ++i)
    signal_file << i << ',' << clean[i] << ',' << noisy[i] << ',' << filtered[i]
                << ',' << ideal_delayed[i] << '\n';

  frequency_file << "omega_rad,normalized_frequency,gain_db,phase_rad,"
                    "group_delay_samples,moving_average_gain_db,"
                    "alias_pair_gain_db\n";
  frequency_file << std::setprecision(17);
  for (auto i = std::size_t{}; i < frequency_size; ++i) {
    auto const normalized = sweep.omega[i] / std::numbers::pi;
    frequency_file << sweep.omega[i] << ',' << normalized << ','
                   << sweep.gain_db[i] << ',' << sweep.phase[i] << ','
                   << sweep.group_delay[i] << ','
                   << sweep.moving_average_gain_db[i] << ','
                   << sweep.alias_gain_db[i] << '\n';
  }
  return true;
}
auto validate_circular_block(samples const &noisy) -> double {
  // X(z) uses x[0] as the constant term, hence high-to-low construction.
  auto const block =
      poly::polynomial_t<double, 3>{noisy[3], noisy[2], noisy[1], noisy[0]};
  auto const remainder = poly::remainder_binomial<4>(block * smoother, 1.0);
  auto expected = std::array<double, 4>{};
  for (auto i = std::size_t{}; i < 4; ++i) {
    for (auto k = std::size_t{}; k < direct_taps.size(); ++k)
      expected[(i + k) % 4] += noisy[i] * direct_taps[k];
  }
  auto worst = 0.0;
  for (auto k = std::size_t{}; k < expected.size(); ++k)
    worst = std::max(
        worst, std::abs(remainder.coeff(static_cast<int>(k)) - expected[k]));
  if (worst > 5.0e-13)
    throw std::runtime_error{"z^4 - 1 circular convolution check failed"};
  return worst;
}
} // namespace

int main(int argc, char **argv) {
  if (argc > 2) {
    std::cerr << "usage: sensor_filter [output-directory]\n";
    return EXIT_FAILURE;
  }

  try {
    auto const clean = make_clean_signal();
    auto const noisy = make_noisy_signal(clean);
    auto const filtered = streaming_convolution(noisy);
    auto const filtered_again = direct_convolution(noisy);
    if (auto const delta = max_abs_delta(filtered, filtered_again);
        delta > 2.0e-15) {
      std::cerr << "time-domain implementations disagree by " << delta << '\n';
      return EXIT_FAILURE;
    }

    auto ideal_delayed = samples{};
    constexpr auto causal_delay = std::size_t{2};
    for (auto n = causal_delay; n < signal_size; ++n)
      ideal_delayed[n] = clean[n - causal_delay];

    auto max_reference_error = 0.0;
    auto max_horner_error = 0.0;
    auto max_polyphase_error = 0.0;
    auto max_baseline_error = 0.0;
    auto max_unit_norm_error = 0.0;
    auto const sweep =
        make_sweep(max_reference_error, max_horner_error, max_polyphase_error,
                   max_baseline_error, max_unit_norm_error);
    auto const circular_error = validate_circular_block(noisy);

    auto coefficient_error = 0.0;
    for (auto k = std::size_t{}; k < filter_taps; ++k)
      coefficient_error = std::max(
          coefficient_error,
          std::abs(smoother.coeff(static_cast<int>(k)) - direct_taps[k]));
    if (coefficient_error > 2.0e-16)
      throw std::runtime_error{"cascade coefficients do not match taps"};

    auto filtered_clean = streaming_convolution(clean);
    auto input_noise = samples{}, output_noise = samples{},
         delay_error = samples{};
    for (auto i = std::size_t{}; i < signal_size; ++i) {
      input_noise[i] = noisy[i] - clean[i];
      output_noise[i] = filtered[i] - filtered_clean[i];
      if (i >= causal_delay)
        delay_error[i] = filtered_clean[i] - ideal_delayed[i];
    }

    std::cout << "polygnition sensor filter\n"
              << "  H(z) = (1 + z + z^2)^2 / 9, z = exp(-i*omega)\n"
              << "  coefficient order: [h4, h3, h2, h1, h0]\n"
              << std::fixed << std::setprecision(6)
              << "  input noise RMS             : " << rms(input_noise) << '\n'
              << "  output noise RMS            : " << rms(output_noise) << '\n'
              << "  clean smoothing error after 2-sample alignment RMS: "
              << rms(delay_error) << '\n'
              << "  DC gain                     : " << sweep.gain_db.front()
              << " dB\n"
              << "  group delay at DC           : " << sweep.group_delay.front()
              << " samples\n"
              << "  max direct-sum response err : " << std::scientific
              << max_reference_error << '\n'
              << "  max ordinary Horner err     : " << max_horner_error << '\n'
              << "  max polyphase err            : " << max_polyphase_error
              << '\n'
              << "  max geometric-sum err       : " << max_baseline_error
              << '\n'
              << "  max unit-circle norm err    : " << max_unit_norm_error
              << '\n'
              << "  circular z^4-1 remainder err: " << circular_error << '\n'
              << std::defaultfloat;

    if (argc == 2 && !write_outputs(std::filesystem::path{argv[1]}, sweep,
                                    clean, noisy, filtered, ideal_delayed))
      return EXIT_FAILURE;
    if (argc == 2)
      std::cout << "  wrote signal.csv and frequency.csv to " << argv[1]
                << '\n';
  } catch (std::exception const &error) {
    std::cerr << "sensor filter validation failed: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
