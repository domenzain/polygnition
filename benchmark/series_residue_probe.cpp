#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <polygnition/modulo.hpp>
#include <polygnition/series.hpp>
#include <string_view>

namespace p = polygnition::polynomial;
using clock_type = std::chrono::steady_clock;
constexpr int order = 12;
using response = p::taylor_series<double, order>;
using taps = std::array<double, order + 1>;

// A unity-gain, two-pole low-pass filter. The impulse response consists of
// coefficients of (1-a)(1-b) / ((1-aq)(1-bq)), where q is one sample of delay.
constexpr auto padded_impulse(double a, double b) {
  response denominator{};
  denominator.coeff<0>() = 1;
  denominator.coeff<1>() = -(a + b);
  denominator.coeff<2>() = a * b;
  return ((1 - a) * (1 - b)) / denominator;
}

constexpr auto impulse(double a, double b) {
  return p::series_quotient<order>((1 - a) * (1 - b),
                                   p::polynomial_t{a * b, -(a + b), 1.});
}

constexpr auto direct_impulse(double a, double b) {
  taps h{};
  h[0] = (1 - a) * (1 - b);
  h[1] = (a + b) * h[0];
  for (int n = 2; n <= order; ++n)
    h[n] = (a + b) * h[n - 1] - (a * b) * h[n - 2];
  return h;
}

constexpr double direct_response(taps const &h, double q) {
  double sum = h.back();
  for (int n = order; n-- > 0;)
    sum = std::fma(sum, q, h[n]);
  return sum;
}

// Near its dark point a detector gives v = 2s - curvature*s². A calibration
// may have more terms; this quadratic lets the probe measure against an exact
// inverse and a small direct coefficient recurrence.
using calibration = p::taylor_series<double, 5>;
constexpr auto inverse_calibration(double curvature) {
  return p::revert_series(calibration{0, 0, 0, -curvature, 2., 0.});
}
constexpr auto direct_calibration(double curvature) {
  std::array<double, 6> c{};
  c[1] = .5;
  for (int n = 2; n <= 5; ++n) {
    double sum{};
    for (int j = 1; j < n; ++j)
      sum += c[j] * c[n - j];
    c[n] = (curvature / 2) * sum;
  }
  return c;
}
double solve_voltage(double curvature, double voltage) {
  return voltage / (1 + std::sqrt(1 - curvature * voltage));
}

// A run-length constrained encoder accepts no two consecutive one bits. The
// number of legal continuations obeys c[n+2]=c[n+1]+c[n]. Counts below use
// uint32_t wraparound so arbitrarily long blocks have reproducible low bits.
using word = std::uint32_t;
constexpr auto x = p::modulo(p::literal<word{1}, word(-1), word(-1)>());
constexpr auto direct_count(unsigned n, word first, word second) {
  for (unsigned i = 0; i < n; ++i) {
    auto next = first + second;
    first = second;
    second = next;
  }
  return first;
}

// Independent fast-doubling reference for (F_n,F_{n+1}).
constexpr std::array<word, 2> fibonacci(std::uint64_t n) {
  if (n == 0)
    return {0, 1};
  auto const [a, b] = fibonacci(n / 2);
  word const c = a * (2u * b - a), d = a * a + b * b;
  if (n % 2 == 0)
    return {c, d};
  return {d, c + d};
}

template <typename F>
void time_case(std::string_view label, unsigned count, F operation) {
  std::array<double, 7> times{};
  double checksum{};
  for (unsigned trial = 0; trial < times.size(); ++trial) {
    auto const start = clock_type::now();
    for (unsigned i = 0; i < count; ++i)
      checksum += operation(i + 37 * trial);
    times[trial] =
        std::chrono::duration<double, std::nano>(clock_type::now() - start)
            .count() /
        count;
  }
  std::ranges::sort(times);
  std::cout << label << ',' << times[3] << ',' << times.front() << ','
            << times.back() << ',' << checksum << '\n';
}

constexpr double first_pole(unsigned i) { return .55 + (i % 127) / 1024.; }
constexpr double discount(unsigned i) { return .25 + (i % 251) / 512.; }
constexpr unsigned horizon(unsigned i) { return 4096 + i % 4096; }

int main(int argc, char **argv) {
  double worst_tap{}, worst_value{}, worst_tail{}, worst_inverse{};
  constexpr double b = .25;
  for (unsigned i = 0; i < 251; ++i) {
    auto const a = first_pole(i), q = discount(i);
    auto const h = impulse(a, b);
    auto const direct = direct_impulse(a, b);
    for (int k = 0; k <= order; ++k) {
      // Partial fractions give an independent analytic impulse coefficient.
      long double const ref = (1.L - a) * (1.L - b) *
                              (std::pow(static_cast<long double>(a), k + 1) -
                               std::pow(static_cast<long double>(b), k + 1)) /
                              (a - b);
      worst_tap =
          std::max(worst_tap, static_cast<double>(std::abs(h.coeff(k) - ref)));
    }
    auto const value = p::evaluate(p::horner, h, q);
    worst_value =
        std::max(worst_value, std::abs(value - direct_response(direct, q)));
    auto const exact = (1 - a) * (1 - b) / ((1 - a * q) * (1 - b * q));
    worst_tail = std::max(worst_tail, std::abs(exact - value));

    auto const inverse = inverse_calibration(a);
    auto const direct_inverse = direct_calibration(a);
    for (int k = 0; k <= 5; ++k)
      if (std::abs(inverse.coeff(k) - direct_inverse[k]) > 1e-14)
        return 1;
    auto const volts = .001 + .0003 * i;
    worst_inverse = std::max(
        worst_inverse, std::abs(inverse(volts) - solve_voltage(a, volts)));

    auto const n = horizon(i);
    auto const w = p::power(x, n);
    if (w.coeff(0) + (i + 1) * w.coeff(1) != direct_count(n, 1, i + 1))
      return 1;
    auto const far = 1000000000000ULL + i;
    auto const far_weights = p::power(x, far);
    auto const [f, g] = fibonacci(far);
    if (far_weights.coeff(0) != g - f || far_weights.coeff(1) != f)
      return 1;
  }
  std::cout << "max_tap_error," << worst_tap << "\nmax_discounted_sum_error,"
            << worst_value << "\nmax_truncation_error," << worst_tail << '\n';
  std::cout << "max_inverse_truncation_error," << worst_inverse << '\n';
  if (worst_inverse > 1e-9)
    return 1;
  if (worst_tap > 1e-14 || worst_value > 1e-14 || worst_tail > 2e-4)
    return 1;
  if (argc == 2 && std::string_view(argv[1]) == "--check-only")
    return 0;

  std::cout << "case,median_ns,min_ns,max_ns,checksum\n";
  constexpr unsigned count = 65536;
  time_case("filter_prepare_padded", count, [](unsigned i) {
    return padded_impulse(first_pole(i), b).coeff(i % (order + 1));
  });
  time_case("filter_prepare_quotient", count, [](unsigned i) {
    return impulse(first_pole(i), b).coeff(i % (order + 1));
  });
  time_case("filter_prepare_recurrence", count, [](unsigned i) {
    return direct_impulse(first_pole(i), b)[i % (order + 1)];
  });
  // Hold the physical model fixed; only the discounted sample weights vary.
  auto const h = impulse(first_pole(argc), b);
  auto const direct = direct_impulse(first_pole(argc), b);
  time_case("filter_apply_horner", count,
            [&](unsigned i) { return p::evaluate(p::horner, h, discount(i)); });
  time_case("filter_apply_direct", count,
            [&](unsigned i) { return direct_response(direct, discount(i)); });
  time_case("inverse_prepare_reversion", count, [](unsigned i) {
    return inverse_calibration(first_pole(i)).coeff(i % 6);
  });
  time_case("inverse_prepare_quadratic", count, [](unsigned i) {
    return direct_calibration(first_pole(i))[i % 6];
  });
  auto const inverse = inverse_calibration(first_pole(argc));
  time_case("inverse_apply_series", count,
            [&](unsigned i) { return inverse(.001 + .0003 * (i % 251)); });
  time_case("inverse_apply_quadratic", count, [&](unsigned i) {
    return solve_voltage(first_pole(argc), .001 + .0003 * (i % 251));
  });
  time_case("jump_prepare_residue", count, [](unsigned i) {
    auto const weights = p::power(x, horizon(i));
    return weights.coeff(0) + weights.coeff(1);
  });
  time_case("jump_prepare_doubling", count,
            [](unsigned i) { return fibonacci(horizon(i))[1]; });
  time_case("jump_prepare_stepping", 4096,
            [](unsigned i) { return direct_count(horizon(i), 1, 1); });
  auto const weights = p::power(x, horizon(argc));
  auto const [f, g] = fibonacci(horizon(argc));
  time_case("jump_apply_residue", count, [&](word i) {
    return weights.coeff(0) * i + weights.coeff(1) * (i ^ 1023u);
  });
  time_case("jump_apply_direct", count,
            [&](word i) { return (g - f) * i + f * (i ^ 1023u); });
}
