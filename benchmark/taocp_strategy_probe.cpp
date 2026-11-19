#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <polygnition/geometric_sum.hpp>
#include <polygnition/newton.hpp>
#include <polygnition/structured.hpp>
#include <string_view>

namespace poly = polygnition::polynomial;
using clock_type = std::chrono::steady_clock;
volatile double probe_sink{};

template <typename F, typename X>
[[gnu::noinline]] double run(F const &evaluate, X const &points,
                             std::size_t repetitions) {
  double checksum{};
  for (std::size_t i = 0; i < repetitions; ++i) {
    auto const value = evaluate(points[i % points.size()]);
    if constexpr (requires { value.first; })
      checksum += value.first + 0.37 * value.second;
    else if constexpr (requires { value.real(); })
      checksum += value.real() + value.imag();
    else
      checksum += value;
  }
  return checksum;
}

template <typename F, typename X>
void measure(std::string_view name, F const &evaluate, X const &points,
             std::size_t repetitions) {
  auto samples = std::array<double, 7>{};
  probe_sink = run(evaluate, points, repetitions / 10);
  for (double &sample : samples) {
    auto const start = clock_type::now();
    probe_sink = run(evaluate, points, repetitions);
    sample = std::chrono::duration<double, std::nano>(clock_type::now() - start)
                 .count() /
             repetitions;
  }
  std::sort(samples.begin(), samples.end());
  std::cout << name << ',' << samples[samples.size() / 2] << '\n';
}

template <int Degree>
void complex_cases(std::array<std::complex<double>, 1024> const &points,
                   std::size_t repetitions, double coefficient_scale) {
  poly::polynomial_t<double, Degree> p{};
  for (int i = 0; i <= Degree; ++i)
    p[i] = coefficient_scale * ((i * 7) % 11 - 5) / 32.0;
  std::cout << "# complex degree " << Degree << '\n';
  measure(
      "complex_horner",
      [&](auto z) { return poly::evaluate(poly::horner, p, z); }, points,
      repetitions);
  measure(
      "complex_automatic",
      [&](auto z) { return poly::evaluate(poly::automatic, p, z); }, points,
      repetitions);
  measure(
      "complex_knuth",
      [&](auto z) { return poly::evaluate(poly::knuth, p, z); }, points,
      repetitions);
  measure(
      "complex_unit_circle",
      [&](auto z) { return poly::evaluate(poly::knuth_unit_circle, p, z); },
      points, repetitions);
}

int main(int argc, char **argv) {
  auto const repetitions =
      argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 200000;
  double const coefficient_scale =
      argc > 2 ? std::strtod(argv[2], nullptr) : 1.0;
  if (!repetitions)
    return 1;
  std::cout
      << std::setprecision(9) << "# " << __VERSION__ << '\n'
      << "# median of seven, retained preparation excluded; nanoseconds per argument\n"
      << "case,ns\n";
  auto points = std::array<double, 1024>{};
  auto circle = std::array<std::complex<double>, 1024>{};
  double max_norm_residual{};
  for (std::size_t i = 0; i < points.size(); ++i) {
    points[i] = -0.99 + i * 1.98 / points.size();
    auto const angle = i * 2.0 * std::acos(-1.0) / circle.size();
    circle[i] = {std::cos(angle), std::sin(angle)};
    max_norm_residual =
        std::max(max_norm_residual, std::abs(std::norm(circle[i]) - 1.0));
  }
  std::cout << "# unit-circle inputs are rounded cos/sin; max |norm(z)-1|="
            << max_norm_residual << '\n';
  complex_cases<2>(circle, repetitions, coefficient_scale);
  complex_cases<32>(circle, repetitions, coefficient_scale);
  complex_cases<128>(circle, repetitions, coefficient_scale);

  poly::polynomial_t<double, 31> odd{};
  for (int d = 1; d <= 31; d += 2)
    odd[31 - d] = coefficient_scale / (d + 1);
  auto const residue = poly::residue_coefficients<2, 1>(odd);
  measure(
      "odd31_horner",
      [&](auto x) { return poly::evaluate(poly::horner, odd, x); }, points,
      repetitions);
  measure(
      "odd31_dorn2",
      [&](auto x) { return poly::evaluate(poly::dorn<2>, odd, x); }, points,
      repetitions);
  measure(
      "odd31_residue",
      [&](auto x) { return poly::evaluate(poly::horner, residue, x * x) * x; },
      points, repetitions);

  poly::polynomial_t<double, 32> dense{};
  for (int d = 0; d <= 32; ++d)
    dense[32 - d] = coefficient_scale / (d + 1);
  measure(
      "pair32_two_horner",
      [&](auto x) {
        return std::pair{poly::evaluate(poly::horner, dense, x),
                         poly::evaluate(poly::horner, dense, -x)};
      },
      points, repetitions);
  measure(
      "pair32_residues",
      [&](auto x) { return poly::evaluate_opposite_points(dense, x); }, points,
      repetitions);

  auto const even_pair = poly::residue_coefficients<2, 0>(dense);
  auto const odd_pair = poly::residue_coefficients<2, 1>(dense);
  measure(
      "pair32_retained_residues",
      [&](auto x) {
        auto const square = x * x;
        auto const e = poly::evaluate(poly::horner, even_pair, square);
        auto const o = poly::evaluate(poly::horner, odd_pair, square);
        return std::pair{polygnition::fma(o, x, e), polygnition::fma(-o, x, e)};
      },
      points, repetitions);

  poly::polynomial_t<double, 63> geometric{};
  std::fill(geometric.begin(), geometric.end(), 1.0);
  measure(
      "geometric64_horner",
      [&](auto x) { return poly::evaluate(poly::horner, geometric, x); },
      points, repetitions);
  measure(
      "geometric64_binary", [](auto x) { return poly::geometric_sum<64>(x); },
      points, repetitions);
}
