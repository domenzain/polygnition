#include "option_stress.hpp"
#include <algorithm>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string_view>
#include <vector>

namespace finance = option_stress;
namespace poly = polygnition::polynomial;

namespace {
void require(bool condition, std::string_view message) {
  if (!condition)
    throw std::runtime_error(std::string(message));
}

// Analytic derivatives of the original pricing formula, not of the interpolant.
struct greeks { long double delta{}, gamma{}, vega{}, vanna{}, volga{}; };
auto reference_greeks(auto const &book, long double s, long double sigma,
                      double hedge) -> greeks {
  greeks g{hedge};
  for (auto const &o : book) {
    auto const root_t = std::sqrt(static_cast<long double>(o.maturity));
    auto const w = sigma * root_t;
    auto const d1 = (std::log(s / o.strike) + finance::rate * o.maturity) / w + w / 2;
    auto const d2 = d1 - w;
    auto const density = std::exp(-d1 * d1 / 2) /
                         std::sqrt(2 * std::numbers::pi_v<long double>);
    auto const vega = s * density * root_t;
    g.delta += o.units * (finance::normal_cdf(d1) - (o.call ? 0 : 1));
    g.gamma += o.units * density / (s * w);
    g.vega += o.units * vega;
    g.vanna += o.units * (-density * d2 / sigma);
    g.volga += o.units * vega * d1 * d2 / sigma;
  }
  return g;
}

// Reject NaN explicitly: std::max alone would silently ignore it.
void record(long double &worst, long double actual, long double expected) {
  require(std::isfinite(actual) && std::isfinite(expected), "non-finite result");
  worst = std::max(worst, std::abs(actual - expected));
}
} // namespace

int main() try {
  auto const book = finance::make_book();
  auto const model = finance::build_model(book);
  auto const path = model.pnl(finance::x_path, finance::y_path);
  static_assert(decltype(path)::degree == finance::spot_degree + 2 * finance::vol_degree);
  auto const fast = poly::prepare(poly::automatic, path,
                                  poly::for_throughput_argument<double>);
  auto const slope = poly::differentiate(path);
  auto const curvature = poly::differentiate(slope);
  auto const dx = poly::differentiate(model.pnl);
  auto const dxx = poly::differentiate(dx);

  // Off-node grid, including every edge and corner of the full fit rectangle.
  long double price_error{}, delta_error{}, gamma_error{}, vega_error{};
  long double vanna_error{}, volga_error{};
  for (int i = 0; i <= 40; ++i) {
    auto const x = -1.0 + 2.0 * i / 40;
    for (int j = 0; j <= 38; ++j) {
      auto const y = -1.0 + 2.0 * j / 38;
      auto const s = finance::spot(static_cast<long double>(x));
      auto const sigma = finance::volatility(static_cast<long double>(y));
      auto const reference = finance::reference_book(book, s, sigma, model.hedge_shares)
                             - model.reference_base;
      record(price_error, model.pnl(x, y), reference);
      auto const g = reference_greeks(book, s, sigma, model.hedge_shares);
      auto const vol_jet = poly::series_expansion<2>(model.pnl(x), y);
      record(delta_error, dx(x, y) / finance::spot_scale, g.delta);
      record(gamma_error, dxx(x, y) / (finance::spot_scale * finance::spot_scale), g.gamma);
      record(vega_error, vol_jet.derivative<1>() / finance::vol_scale * 0.01, g.vega * 0.01);
      record(vanna_error, poly::differentiate(dx(x))(y) /
             (finance::spot_scale * finance::vol_scale) * 0.01, g.vanna * 0.01);
      record(volga_error, vol_jet.derivative<2>() /
             (finance::vol_scale * finance::vol_scale) * 0.0001, g.volga * 0.0001);
    }
  }

  // Prime-sized batch exercises both full SIMD blocks and the remainder loop.
  std::vector<double> severities(1009), values(severities.size());
  for (std::size_t i = 0; i < severities.size(); ++i) {
    severities[i] = -1.0 + 2.0 * double(i) / double(severities.size() - 1);
    finance::check_severity(severities[i]);
  }
  (void)fast(poly::batch_input(severities), poly::batch_output(values));
  long double path_error{}, composition_error{}, slope_error{}, curvature_error{};
  long double batch_error{};
  for (std::size_t i = 0; i < severities.size(); ++i) {
    auto const t = severities[i];
    auto const x = finance::x_path(t), y = finance::y_path(t);
    auto const s = finance::spot(static_cast<long double>(x));
    auto const sigma = finance::volatility(static_cast<long double>(y));
    auto const reference = finance::reference_book(book, s, sigma, model.hedge_shares)
                           - model.reference_base;
    record(path_error, values[i], reference);
    record(composition_error, path(t), model.pnl(x, y));
    auto const wide_value = poly::evaluate(poly::horner, path, static_cast<long double>(t));
    record(batch_error, values[i], wide_value);
    auto const g = reference_greeks(book, s, sigma, model.hedge_shares);
    auto const ds = -finance::spot_scale;
    auto const dv = finance::vol_scale * poly::differentiate(finance::y_path)(t);
    auto const ddv = finance::vol_scale * 0.5;
    record(slope_error, slope(t), g.delta * ds + g.vega * dv);
    record(curvature_error, curvature(t), g.gamma * ds * ds +
           2 * g.vanna * ds * dv + g.volga * dv * dv + g.vega * ddv);
  }

  // The bound describes evaluation of the stored path coefficients only. It
  // does not certify interpolation, aggregation, substitution or the BS model.
  using algorithm = typename decltype(fast)::algorithm_type;
  auto const roundoff_bound = poly::error_bound(algorithm{}, path, 1.0);
  auto const wide_bound = poly::error_bound(poly::horner, path, 1.0L);
  auto const jet = poly::series_expansion<2>(path, 0.0);
  require(std::abs(jet.derivative<0>()) < 1e-8, "base P&L is not zero");
  require(std::abs(jet.derivative<1>() - slope(0.0)) < 1e-8, "Taylor slope mismatch");
  require(std::abs(jet.derivative<2>() - curvature(0.0)) < 1e-8, "Taylor curvature mismatch");
  // Spot differentiation leaves a polynomial in volatility: retain the cross risk.
  auto const spot_jet = poly::series_expansion<2>(model.pnl, 0.0);
  require(std::abs(spot_jet.derivative<1>()(0.0) / finance::spot_scale) < 1e-8,
          "spot hedge did not neutralize proxy delta");

  for (auto bad : {-1.001, 1.001, std::numeric_limits<double>::infinity(),
                   std::numeric_limits<double>::quiet_NaN()}) {
    bool rejected = false;
    try { finance::check_severity(bad); }
    catch (std::out_of_range const &) { rejected = true; }
    require(rejected, "invalid stress severity accepted");
  }

  std::cout << std::scientific << std::setprecision(6)
            << "max full-rectangle P&L error ($): " << price_error
            << "\nmax path P&L error ($): " << path_error
            << "\nmax delta / gamma errors: " << delta_error << " / " << gamma_error
            << "\nmax vega / vanna / volga errors (vol points, squared for volga): "
            << vega_error << " / " << vanna_error << " / " << volga_error
            << "\nmax path slope / curvature errors: " << slope_error << " / " << curvature_error
            << "\nmax composition discrepancy ($): " << composition_error
            << "\nmax batch evaluation discrepancy ($): " << batch_error
            << "\npath evaluation roundoff bound ($): " << roundoff_bound << '\n';
  // Financial accuracy requirements, independent of measured timing.
  require(price_error < 0.01L && path_error < 0.01L, "P&L error exceeds one cent");
  require(delta_error < 0.001L && gamma_error < 0.001L, "spot Greek error");
  require(vega_error < 0.01L && vanna_error < 0.01L && volga_error < 0.01L,
          "volatility Greek error");
  require(slope_error < 0.01L && curvature_error < 0.1L, "stress chain-rule error");
  require(composition_error < 1e-6L, "composition changed the proxy");
  require(batch_error <= roundoff_bound + wide_bound, "batch roundoff budget exceeded");

  auto const vol_jet = poly::series_expansion<2>(model.pnl(0.0), 0.0);
  std::cout << std::fixed << std::setprecision(2)
            << "\n32 positions; spot hedge: " << model.hedge_shares << " shares"
            << "\nbase delta (shares): " << spot_jet.derivative<1>()(0.0) / finance::spot_scale
            << "; gamma (shares/$): " << spot_jet.derivative<2>()(0.0) /
                (finance::spot_scale * finance::spot_scale)
            << "; vega ($/vol point): " << vol_jet.derivative<1>() / finance::vol_scale * 0.01
            << "\nseverity,spot,volatility_percent,pnl,quadratic_pnl\n";
  for (auto t : {-1.0, -0.5, 0.0, 0.5, 1.0})
    std::cout << t << ',' << finance::spot(finance::x_path(t)) << ','
              << 100 * finance::volatility(finance::y_path(t)) << ',' << fast(t) << ','
              << jet.derivative<1>() * t + jet.derivative<2>() * t * t / 2 << '\n';
  return EXIT_SUCCESS;
} catch (std::exception const &e) {
  std::cerr << "option stress example failed: " << e.what() << '\n';
  return EXIT_FAILURE;
}
