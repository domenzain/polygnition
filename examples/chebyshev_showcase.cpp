// Compile-Time Certified Chebyshev Toolkit
//
// The interesting math in this file happens inside static_asserts: if it
// compiles, the compiler has built T₇ symbolically, proved a differential
// identity, found all seven roots, used those roots to preprocess Knuth–Eve,
// and checked the preprocessed evaluator against certified error budgets.
//
//   §1  Compile-time polynomial algebra
//   §2  Higher-order root finding from Taylor jets
//   §3  Self-bootstrapping Knuth–Eve preprocessing
//   §4  Certified accuracy
//   §5  One call shape, many argument shapes

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <polygnition/arithmetic.hpp>
#include <polygnition/poly.hpp>
#include <polygnition/prepared.hpp>
#include <polygnition/taylor.hpp>
#include <vector>

namespace poly = polygnition::polynomial;

namespace {
// §1  Compile-time polynomial algebra
inline constexpr auto x = poly::literal<1.0, 0.0>(); // the monomial x

// Tₙ = 2x·Tₙ₋₁ − Tₙ₋₂, assembled as static polynomial algebra.
template <int N> consteval auto chebyshev() {
  if constexpr (N == 0) {
    return poly::constant<1>;
  } else if constexpr (N == 1) {
    return x;
  } else {
    return poly::constant<2> * x * chebyshev<N - 1>() - chebyshev<N - 2>();
  }
}

inline constexpr auto t6 = chebyshev<6>(); // T₆ = 32x⁶ − 48x⁴ + 18x² − 1
inline constexpr auto t7 = chebyshev<7>(); // T₇ = 64x⁷ − 112x⁵ + 56x³ − 7x

// Exact symbolic proof:
//   (1 − x²)·T₇′(x)  ≡  7·(T₆(x) − x·T₇(x))
static_assert((poly::constant<1> - x * x) * poly::differentiate(t7) ==
              poly::constant<7> * (t6 - x * t7));

// §2  Higher-order root finding from Taylor jets
// Super-Halley uses f, f′, and f″ at the current point. A single
// series_expansion<2> pass pushes an order-2 Taylor jet through the ordinary
// Horner evaluator, so the root finder gets derivatives from the library
// instead of maintaining hand-written derivative polynomials.
template <typename T, int N>
[[nodiscard]] constexpr auto super_halley(poly::polynomial_t<T, N> const &p,
                                          T x0) -> T {
  auto x = x0;
  for (auto i = 0; i < 3; ++i) {
    auto const [value, slope, curvature] =
        poly::series_expansion<2>(p, x).jet();
    auto const ratio = value / slope;
    auto const log_curvature = value * curvature / (slope * slope);
    // Super-Halley correction: cubic convergence for simple roots, with only
    // second derivative data. Three fixed iterations are enough for T₇ here.
    auto const step =
        ratio * (T{1} + log_curvature / (T{2} * (T{1} - log_curvature)));
    if (x - step == x)
      break;
    x -= step;
  }
  return x;
}

// All real roots, largest first: start from a Cauchy radius, deflate by long
// division, then polish every root against the undeflated polynomial.
template <typename T, int N>
[[nodiscard]] constexpr auto real_roots(poly::polynomial_t<T, N> const &p)
    -> std::array<T, N> {
  auto roots = std::array<T, N>{};
  if constexpr (N == 1) {
    roots[0] = -p[1] / p[0];
  } else {
    auto radius = T{1};
    for (auto i = 1; i <= N; ++i) {
      auto const m = T{1} + poly::magnitude_bound<T>(p[i]) /
                                poly::magnitude_bound<T>(p[0]);
      radius = std::max(radius, m);
    }

    roots[0] = super_halley(p, radius);
    auto const factor = poly::polynomial_t{T{1}, -roots[0]};
    auto const rest = real_roots(poly::divide_monic(p, factor).first);
    std::ranges::copy(rest, roots.begin() + 1);
    for (auto &root : roots) {
      root = super_halley(p, root);
    }
  }
  return roots;
}

template <poly::polynomial_t P>
[[nodiscard]] constexpr auto real_roots(poly::static_poly<P>) {
  return real_roots(P);
}

// Computed by the compiler.
inline constexpr auto roots = real_roots(t7);

// The roots match the closed forms cos((2k−1)π/14) to the requested tolerance.
// The constexpr abs helper keeps this check portable to libc++.
static_assert([] {
  constexpr auto exact = std::array{0.9749279121818236,  0.7818314824680298,
                                    0.4338837391175581,  0.0,
                                    -0.4338837391175581, -0.7818314824680298,
                                    -0.9749279121818236};
  return std::ranges::equal(roots, exact, [](double root, double reference) {
    return poly::magnitude_bound<double>(root - reference) <= 1e-12;
  });
}());

// §3  Self-bootstrapping Knuth–Eve preprocessing
// Knuth–Eve preprocessing needs roots of the odd part as its α values.
// The compile-time root finder supplies them, and preprocessing rechecks the
// remainders during constant evaluation.
inline constexpr auto t7_eve =
    poly::preprocess_knuth_eve(t7, real_roots(poly::knuth_eve_odd_part(t7)));

// Certified agreement, checked at compile time: the two evaluators differ by
// less than the sum of their proven rounding budgets.
static_assert([] {
  auto const budget = poly::error_bound(poly::knuth_eve, t7_eve, 1.0) +
                      poly::error_bound(t7, 1.0);
  for (auto const value : {-1.0, -0.7317, -0.25, 0.0, 0.31831, 0.5, 0.987,
                           1.0}) {
    auto const delta = t7_eve(value) - t7(value);
    if (poly::magnitude_bound<double>(delta) > budget) {
      return false;
    }
  }
  return true;
}());

// §4 + §5  Certified accuracy, many argument shapes
template <std::size_t N>
[[nodiscard]] auto max_abs_delta(std::array<double, N> const &lhs,
                                 std::array<double, N> const &rhs) -> double {
  auto worst = 0.0;
  for (auto i = std::size_t{}; i < N; ++i) {
    worst = std::max(worst, std::abs(lhs[i] - rhs[i]));
  }
  return worst;
}
} // namespace

int main() {
  std::cout << "polygnition Chebyshev showcase\n\n";

  std::cout << std::setprecision(17);
  std::cout << "roots of T7, found and checked at compile time:\n ";
  for (auto const root : roots) {
    std::cout << ' ' << std::showpos << root;
  }
  std::cout << std::noshowpos << "\n\n";

  // Tuned batch evaluation: strategy, SIMD width, and unroll come from the
  // configured target profile, but the call shape stays range-in/range-out.
  auto xs = std::vector<double>(1 << 16);
  auto ys = std::vector<double>(xs.size());
  for (auto i = std::size_t{}; i < xs.size(); ++i) {
    xs[i] = -1.0 + 2.0 * static_cast<double>(i) /
                       static_cast<double>(xs.size() - 1);
  }
  (void)poly::evaluate(t7, poly::batch_input(xs), poly::batch_output(ys));

  auto extreme = 0.0;
  auto worst_eve = 0.0;
  for (auto i = std::size_t{}; i < xs.size(); ++i) {
    extreme = std::max(extreme, std::abs(ys[i]));
    worst_eve = std::max(worst_eve, std::abs(t7_eve(xs[i]) - ys[i]));
  }

  auto const horner_bound = poly::error_bound(t7, 1.0);
  auto const eve_budget =
      poly::error_bound(poly::knuth_eve, t7_eve, 1.0) + horner_bound;

  // Runtime smoke check mirrors the compile-time budget check over a denser
  // grid and verifies the expected Chebyshev equioscillation.
  if (std::abs(extreme - 1.0) > 1e-15 || worst_eve > eve_budget) {
    std::cerr << "Chebyshev showcase accuracy check failed\n";
    return EXIT_FAILURE;
  }

  std::cout << "equioscillation: max|T7| on [-1,1] = " << extreme
            << "  (certified eval error <= " << std::scientific
            << std::setprecision(3) << horner_bound << ")\n";
  std::cout << "Knuth–Eve vs Horner: max deviation " << worst_eve
            << "  (budget " << eve_budget << ")\n";

  // Same polynomial call, four lanes at once.
  auto const lane = t7(polygnition::lanes<double, 4>{0.25});
  std::cout << std::defaultfloat << std::setprecision(17);
  std::cout << "T7(0.25) x4 lanes  = " << lane[0] << '\n';

  // Complex points use the real-coefficient evaluation machinery.
  auto const complex_value = t7(std::complex{0.6, 0.8});
  std::cout << std::fixed << std::setprecision(6);
  std::cout << "T7(0.6+0.8i)       = " << complex_value.real() << std::showpos
            << complex_value.imag() << std::noshowpos << "i\n";

  // Split-complex SoA batches around the unit circle.
  auto real = std::array<double, 8>{};
  auto imag = std::array<double, 8>{};
  auto out_real = std::array<double, 8>{};
  auto out_imag = std::array<double, 8>{};
  for (auto k = 0; k < 8; ++k) {
    real[k] = std::cos(k * std::numbers::pi / 8);
    imag[k] = std::sin(k * std::numbers::pi / 8);
  }
  (void)poly::evaluate(t7,
                       poly::split_complex_input(real, imag),
                       poly::split_complex_output(out_real, out_imag));
  std::cout << "T7(e^{i*3pi/8})    = " << out_real[3] << std::showpos
            << out_imag[3] << std::noshowpos << "i  (SoA batch)\n";

  // Freeze the automatic strategy choice into a reusable evaluator.
  auto const fast = poly::prepare(poly::automatic, t7);
  std::cout << std::defaultfloat << std::setprecision(17);
  std::cout << "prepared T7(0.3)   = " << fast(0.3) << '\n';

  return EXIT_SUCCESS;
}
