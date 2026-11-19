#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <polygnition/arithmetic.hpp>
#include <polygnition/poly.hpp>
#include <polygnition/prepared.hpp>
#include <polygnition/taylor.hpp>
#include <string_view>
#include <type_traits>

namespace poly = polygnition::polynomial;

namespace {
struct sample_point {
  std::string_view name;
  double x;
  double y;
  double luminance;
};

constexpr auto radial_scale =
    poly::literal<0.001621, -0.009271, 0.026731, -0.041442, 1.0>();
constexpr auto film_curve = poly::literal<
    0.0015, -0.0062, 0.0101, -0.0125, 0.0080, 0.0030, -0.0070, 0.0110,
    -0.0150, 0.0180, -0.0200, 0.0210, -0.0190, 0.0160, -0.0120, 0.0080,
    0.0125, -0.0800, 0.2100, 0.7300, 0.0400>();
constexpr auto biquad_num = poly::literal<0.206572083826147,
                                          0.413144167652294,
                                          0.206572083826147>();
constexpr auto biquad_den =
    poly::literal<0.195815712655833, -0.369527377351241, 1.0>();

template <typename Algorithm> void print_algorithm(std::ostream &out) {
  if constexpr (std::same_as<Algorithm, poly::algorithm::horner_t>) {
    out << "Horner";
  } else if constexpr (std::same_as<Algorithm, poly::algorithm::knuth_t>) {
    out << "Knuth complex recurrence";
  } else if constexpr (std::same_as<Algorithm, poly::algorithm::motzkin_t>) {
    out << "Motzkin quartic";
  } else if constexpr (std::same_as<Algorithm,
                                    poly::algorithm::multivariate_horner_t>) {
    out << "multivariate Horner";
  } else if constexpr (std::same_as<Algorithm, poly::algorithm::estrin_t>) {
    out << "Estrin";
  } else if constexpr (std::same_as<Algorithm, poly::algorithm::compensated_t>) {
    out << "compensated Horner";
  } else if constexpr (std::same_as<Algorithm, poly::algorithm::knuth_eve_t>) {
    out << "Knuth-Eve";
  } else if constexpr (requires { Algorithm::stride; }) {
    out << "Dorn<" << Algorithm::stride << ">";
  } else {
    out << "custom strategy";
  }
}

template <std::size_t N>
[[nodiscard]] auto max_abs_delta(std::array<double, N> const &lhs,
                                 std::array<double, N> const &rhs) -> double {
  auto worst = 0.0;
  for (auto i = std::size_t{}; i < N; ++i) {
    worst = std::max(worst, std::abs(lhs[i] - rhs[i]));
  }
  return worst;
}

[[nodiscard]] auto magnitude_db(std::complex<double> value) -> double {
  return 20.0 * std::log10(std::abs(value));
}
} // namespace

int main() {
  using radial_poly = std::remove_cvref_t<decltype(radial_scale)>;
  using filter_poly = std::remove_cvref_t<decltype(biquad_num)>;
  using radial_strategy = poly::selected_algorithm_t<radial_poly, double>;
  using filter_batch =
      poly::selected_batch_t<filter_poly, polygnition::split_complex<double>>;

  static_assert(poly::effective_degree(radial_scale) == 4);
  static_assert(poly::effective_degree(poly::differentiate(radial_scale)) == 3);
  static_assert(sizeof(poly::bind(poly::automatic, radial_scale)) == 1);

  constexpr auto samples = std::array{
      sample_point{"center key", 0.00, 0.00, 0.18},
      sample_point{"upper third", -0.34, 0.27, 0.42},
      sample_point{"face highlight", 0.18, -0.21, 0.73},
      sample_point{"left edge", -0.88, -0.06, 0.31},
      sample_point{"right edge", 0.91, 0.14, 0.64},
      sample_point{"top corner", -0.72, 0.58, 0.52},
      sample_point{"flare", 0.49, -0.67, 0.96},
      sample_point{"shadow detail", -0.53, -0.61, 0.07},
  };

  auto q = std::array<double, samples.size()>{};
  auto linear_luma = std::array<double, samples.size()>{};
  for (auto i = std::size_t{}; i < samples.size(); ++i) {
    q[i] = samples[i].x * samples[i].x + samples[i].y * samples[i].y;
    linear_luma[i] = samples[i].luminance;
  }

  auto runtime_radial =
      poly::polynomial_t{0.001621, -0.009271, 0.026731, -0.041442, 1.0};
  auto const prepared_radial = poly::prepare(poly::motzkin, runtime_radial);
  auto radial_out = std::array<double, samples.size()>{};
  auto radial_reference = std::array<double, samples.size()>{};
  (void)prepared_radial(poly::batch_input(q), poly::batch_output(radial_out));
  (void)poly::evaluate(poly::horner, runtime_radial,
                       poly::batch_input(q),
                       poly::batch_output(radial_reference));

  auto const radial_mismatch = max_abs_delta(radial_out, radial_reference);
  if (radial_mismatch > 1e-12) {
    std::cerr << "prepared radial evaluator drifted from Horner by "
              << radial_mismatch << '\n';
    return EXIT_FAILURE;
  }

  auto const tuned_tone =
      poly::prepare(poly::automatic, film_curve,
                    poly::for_throughput_argument<double>);
  using tone_batch_plan = typename decltype(tuned_tone)::plan_type;
  auto display_luma = std::array<double, samples.size()>{};
  (void)tuned_tone(poly::batch_input(linear_luma),
                   poly::batch_output(display_luma));

  constexpr auto spectrum_bins = std::size_t{17};
  auto real = std::array<double, spectrum_bins>{};
  auto imag = std::array<double, spectrum_bins>{};
  auto numerator_real = std::array<double, spectrum_bins>{};
  auto numerator_imag = std::array<double, spectrum_bins>{};
  auto denominator_real = std::array<double, spectrum_bins>{};
  auto denominator_imag = std::array<double, spectrum_bins>{};
  auto response_db = std::array<double, spectrum_bins>{};

  auto const pi = std::acos(-1.0);
  for (auto i = std::size_t{}; i < spectrum_bins; ++i) {
    auto const omega =
        pi * static_cast<double>(i) / static_cast<double>(spectrum_bins - 1);
    real[i] = std::cos(omega);
    imag[i] = -std::sin(omega);
  }

  (void)poly::evaluate(poly::automatic, biquad_num,
                       poly::split_complex_input(real, imag),
                       poly::split_complex_output(numerator_real,
                                                  numerator_imag));
  (void)poly::evaluate(poly::automatic, biquad_den,
                       poly::split_complex_input(real, imag),
                       poly::split_complex_output(denominator_real,
                                                  denominator_imag));

  for (auto i = std::size_t{}; i < spectrum_bins; ++i) {
    auto const numerator =
        std::complex<double>{numerator_real[i], numerator_imag[i]};
    auto const denominator =
        std::complex<double>{denominator_real[i], denominator_imag[i]};
    response_db[i] = magnitude_db(numerator / denominator);

    auto const scalar = biquad_num(std::complex<double>{real[i], imag[i]}) /
                        biquad_den(std::complex<double>{real[i], imag[i]});
    if (std::abs(response_db[i] - magnitude_db(scalar)) > 1e-10) {
      std::cerr << "split-complex batch response drifted at bin " << i << '\n';
      return EXIT_FAILURE;
    }
  }

  auto const focus_q = q[4];
  auto const radial_sensitivity = poly::series_expansion<2>(radial_scale, focus_q);
  auto const radial_error = poly::error_bound(poly::automatic, radial_scale, 1.0);
  auto const tone_error = poly::error_bound(poly::automatic, film_curve, 1.0);

  std::cout << "polygnition camera pipeline\n\n";

  std::cout << "selected scalar radial strategy : ";
  print_algorithm<radial_strategy>(std::cout);
  std::cout << "\nselected film batch strategy    : ";
  print_algorithm<typename tone_batch_plan::algorithm_type>(std::cout);
  std::cout << " across " << tone_batch_plan::lanes << " lane(s), unroll "
            << tone_batch_plan::unroll << '\n';
  std::cout << "selected complex sweep strategy : ";
  print_algorithm<typename filter_batch::algorithm_type>(std::cout);
  std::cout << " across " << filter_batch::lanes << " lane(s)\n\n";

  std::cout << std::fixed << std::setprecision(5);
  std::cout << "per-sample lens and film-curve pass\n";
  std::cout << "  point             q        scale    x'       y'       luma'\n";
  for (auto i = std::size_t{}; i < samples.size(); ++i) {
    auto const distorted_x = samples[i].x * radial_out[i];
    auto const distorted_y = samples[i].y * radial_out[i];
    auto const luma = std::clamp(display_luma[i], 0.0, 1.0);
    std::cout << "  " << std::left << std::setw(15) << samples[i].name
              << std::right << std::setw(8) << q[i] << std::setw(9)
              << radial_out[i] << std::setw(9) << distorted_x << std::setw(9)
              << distorted_y << std::setw(9) << luma << '\n';
  }

  std::cout << "\nradial Taylor expansion at q=" << focus_q << '\n';
  std::cout << "  scale       : " << radial_sensitivity.derivative<0>() << '\n';
  std::cout << "  d scale/dq  : " << radial_sensitivity.derivative<1>() << '\n';
  std::cout << "  d2 scale/dq2: " << radial_sensitivity.derivative<2>() << '\n';
  std::cout << "  error budget: radial <= " << std::scientific
            << std::setprecision(3) << radial_error << ", film <= "
            << tone_error << std::fixed << std::setprecision(5) << '\n';

  std::cout << "\nbiquad response on the unit circle\n";
  for (auto bin : {0U, 2U, 4U, 8U, 12U, 16U}) {
    auto const normalized_frequency =
        static_cast<double>(bin) / static_cast<double>(spectrum_bins - 1);
    std::cout << "  " << std::setw(5) << normalized_frequency << " pi rad"
              << " -> ";
    if (std::isfinite(response_db[bin])) {
      std::cout << std::setw(8) << response_db[bin] << " dB\n";
    } else {
      std::cout << "deep notch\n";
    }
  }

  return EXIT_SUCCESS;
}
