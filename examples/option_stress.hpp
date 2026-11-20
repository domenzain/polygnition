// A reusable two-factor option-book proxy, reduced algebraically to stress paths.
// See docs/finance.md for the financial assumptions and numerical error budget.
#pragma once
#include <array>
#include <cmath>
#include <numbers>
#include <polygnition/arithmetic.hpp>
#include <polygnition/prepared.hpp>
#include <polygnition/taylor.hpp>
#include <stdexcept>
#include <utility>

namespace option_stress {
namespace poly = polygnition::polynomial;

inline constexpr int spot_degree = 12;
inline constexpr int vol_degree = 8;
inline constexpr double rate = 0.03;
inline constexpr double spot_scale = 15.0;
inline constexpr double vol_scale = 0.05;
inline constexpr auto spot = poly::literal<spot_scale, 100.0>();
inline constexpr auto volatility = poly::literal<vol_scale, 0.25>();

// t is stress severity, not calendar time. t=1: spot -15%, vol +5 points.
inline constexpr auto x_path = poly::literal<-1.0, 0.0>();
inline constexpr auto y_path = poly::literal<0.25, 0.75, 0.0>();
static_assert(x_path(0.0) == 0.0 && y_path(0.0) == 0.0);
static_assert(x_path(1.0) == -1.0 && y_path(1.0) == 1.0);

using vol_polynomial = poly::polynomial_t<double, vol_degree>;
using surface = poly::polynomial_t<vol_polynomial, spot_degree>;

struct option {
  double strike, maturity, units; // units include the contract multiplier
  bool call;
  // Invariants hoisted out of the double-precision pricing benchmark.
  double log_strike, root_time, discounted_strike;
};

inline auto make_book() {
  std::array<option, 32> book{};
  for (std::size_t i = 0; i < book.size(); ++i) {
    auto const strike = 80.0 + 40.0 * double(i) / double(book.size() - 1);
    auto const maturity = 0.75 + 0.25 * double(i % 6);
    auto const units = 100.0 * (25.0 + 5.0 * double(i % 7)) *
                       (i % 3 == 0 ? 1.0 : -1.0);
    book[i] = {strike, maturity, units, i % 2 == 0, std::log(strike),
               std::sqrt(maturity), strike * std::exp(-rate * maturity)};
  }
  return book;
}

template <typename T> auto normal_cdf(T x) -> T {
  return T{0.5} * std::erfc(-x / std::sqrt(T{2}));
}

// European options, no dividends, constant rate and common volatility factor.
// Direct put/call formulas avoid a put-call-parity subtraction for puts.
inline auto reference_price(option const &o, long double s, long double sigma)
    -> long double {
  auto const w = sigma * std::sqrt(static_cast<long double>(o.maturity));
  auto const d1 = (std::log(s / o.strike) + rate * o.maturity) / w + w / 2;
  auto const d2 = d1 - w;
  auto const k = o.strike * std::exp(-static_cast<long double>(rate) * o.maturity);
  return o.call ? s * normal_cdf(d1) - k * normal_cdf(d2)
                : k * normal_cdf(-d2) - s * normal_cdf(-d1);
}

inline auto reference_book(auto const &book, long double s, long double sigma,
                           double hedge) -> long double {
  auto value = static_cast<long double>(hedge) * s;
  for (auto const &o : book)
    value += o.units * reference_price(o, s, sigma);
  return value;
}

inline auto price_book(auto const &book, double s, double sigma, double hedge)
    -> double {
  auto value = hedge * s;
  auto const log_s = std::log(s);
  for (auto const &o : book) {
    auto const w = sigma * o.root_time;
    auto const d1 = (log_s - o.log_strike + rate * o.maturity) / w + w / 2;
    auto const d2 = d1 - w;
    value += o.units *
             (o.call ? s * normal_cdf(d1) - o.discounted_strike * normal_cdf(d2)
                     : o.discounted_strike * normal_cdf(-d2) - s * normal_cdf(-d1));
  }
  return value;
}

// Generate the interpolation basis with the public, zero-storage algebra.
template <int N> consteval auto chebyshev() {
  if constexpr (N == 0)
    return poly::constant<1>;
  else if constexpr (N == 1)
    return poly::literal<1, 0>();
  else
    return 2 * poly::literal<1, 0>() * chebyshev<N - 1>() - chebyshev<N - 2>();
}
static_assert(chebyshev<3>() == poly::literal<4, 0, -3, 0>());

template <int N> consteval auto basis() {
  return []<std::size_t... I>(std::index_sequence<I...>) {
    return std::array{([] {
      constexpr auto mode = chebyshev<int(I)>();
      poly::polynomial_t<long double, N> p{};
      for (int d = 0; d <= int(I); ++d)
        p[N - d] = mode.coeff(d);
      return p;
    }())...};
  }(std::make_index_sequence<N + 1>{});
}

template <int N> auto node(int j) -> long double {
  return std::cos(std::numbers::pi_v<long double> * (j + 0.5L) / (N + 1));
}

// A separable Chebyshev transform. T can itself be a polynomial, so the same
// routine builds each volatility slice and then the polynomial of slices.
template <int N, typename T>
auto interpolate(std::array<T, N + 1> const &samples) {
  constexpr auto basis_polynomials = basis<N>();
  poly::polynomial_t<T, N> result{};
  for (int k = 0; k <= N; ++k) {
    T coefficient{};
    for (int j = 0; j <= N; ++j)
      coefficient = coefficient + samples[j] *
          std::cos(std::numbers::pi_v<long double> * k * (j + 0.5L) / (N + 1));
    coefficient = coefficient * ((k == 0 ? 1.0L : 2.0L) / (N + 1));
    result = result + poly::polynomial_t<T, 0>{coefficient} * basis_polynomials[k];
  }
  return result;
}

inline auto fit(option const &o) -> surface {
  using wide_vol = poly::polynomial_t<long double, vol_degree>;
  std::array<wide_vol, spot_degree + 1> slices{};
  for (int i = 0; i <= spot_degree; ++i) {
    std::array<long double, vol_degree + 1> samples{};
    for (int j = 0; j <= vol_degree; ++j)
      samples[j] = reference_price(o, spot(node<spot_degree>(i)),
                                  volatility(node<vol_degree>(j)));
    slices[i] = interpolate<vol_degree>(samples);
  }
  auto const wide = interpolate<spot_degree>(slices);
  surface result{};
  for (int i = 0; i <= spot_degree; ++i)
    for (int j = 0; j <= vol_degree; ++j)
      result[i][j] = static_cast<double>(wide[i][j]);
  return result;
}

struct model {
  surface pnl;
  double hedge_shares;
  long double reference_base;
};

inline auto build_model(auto const &book) -> model {
  surface value{};
  for (auto const &o : book)
    value = value + o.units * fit(o);

  // Hedge today's spot delta, retaining gamma, vega, vanna and volga.
  auto const hedge = -poly::differentiate(value)(0.0, 0.0) / spot_scale;
  using line = poly::polynomial_t<int, 1>;
  constexpr auto x = poly::static_poly<
      poly::polynomial_t<line, 1>{line{0, 1}, line{0, 0}}>{};
  value = value + hedge * spot(x);
  return {value - value(0.0, 0.0), hedge,
          reference_book(book, 100.0L, 0.25L, hedge)};
}

inline void check_severity(double t) {
  if (!std::isfinite(t) || t < -1.0 || t > 1.0)
    throw std::out_of_range("stress severity must be finite and in [-1,1]");
}

} // namespace option_stress
