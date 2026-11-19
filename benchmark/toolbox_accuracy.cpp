#include <polygnition/geometric_sum.hpp>
#include <polygnition/newton.hpp>
#include <polygnition/poly.hpp>
#include <polygnition/prepared.hpp>
#include <polygnition/taylor.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace poly = polygnition::polynomial;

namespace {

using std::numeric_limits;

constexpr auto nan_value() -> long double {
  return numeric_limits<long double>::quiet_NaN();
}

constexpr auto infinity_value() -> long double {
  return numeric_limits<long double>::infinity();
}

[[nodiscard]] constexpr auto compiler_description() -> std::string_view {
#if defined(__clang__)
  return "clang " __clang_version__;
#elif defined(__GNUC__)
  return "gcc " __VERSION__;
#elif defined(_MSC_VER)
  return "msvc ";
#else
  return "unknown";
#endif
}

struct metrics {
  long double absolute_error{};
  long double relative_error{};
  long double scaled_forward_error{};
  long double relative_error_status{};
};

[[nodiscard]] auto compare(long double raw, long double reference,
                           long double reference_floor) -> metrics {
  auto result = metrics{};
  if (std::isfinite(raw) && std::isfinite(reference)) {
    result.absolute_error = std::abs(raw - reference);
  } else if (std::isnan(raw) || std::isnan(reference)) {
    result.absolute_error = nan_value();
  } else if (raw == reference) {
    result.absolute_error = 0.0L;
  } else {
    result.absolute_error = infinity_value();
  }

  if (reference == 0.0L) {
    result.relative_error = nan_value();
    result.relative_error_status = 0.0L;
  } else {
    result.relative_error = result.absolute_error / std::abs(reference);
    result.relative_error_status = 1.0L;
  }
  auto const denominator = std::max(std::abs(reference), reference_floor);
  if (denominator == 0.0L) {
    if (std::isnan(result.absolute_error))
      result.scaled_forward_error = nan_value();
    else
      result.scaled_forward_error =
          result.absolute_error == 0.0L ? 0.0L : infinity_value();
  } else {
    result.scaled_forward_error = result.absolute_error / denominator;
  }
  return result;
}

template <typename T> [[nodiscard]] auto type_name() -> std::string_view {
  if constexpr (std::same_as<T, float>)
    return "float";
  else
    return "double";
}

template <typename T> [[nodiscard]] auto unique_values(std::vector<T> values) {
  auto result = std::vector<T>{};
  result.reserve(values.size());
  for (auto const value : values) {
    if (std::ranges::find(result, value) == result.end())
      result.push_back(value);
  }
  return result;
}

template <typename T> [[nodiscard]] auto root_points() -> std::vector<T> {
  auto values = std::vector<T>{T{0}, T{1}, T{2}};
  values.push_back(std::nextafter(T{1}, T{0}));
  values.push_back(std::nextafter(T{1}, T{2}));
  auto const largest_exponent = std::same_as<T, float> ? 26 : 52;
  for (auto exponent = 2; exponent <= largest_exponent; ++exponent) {
    auto const delta = std::ldexp(1.0L, -exponent);
    values.push_back(static_cast<T>(1.0L - delta));
    values.push_back(static_cast<T>(1.0L + delta));
  }
  return unique_values(std::move(values));
}

template <typename T> [[nodiscard]] auto shifted_points() -> std::vector<T> {
  constexpr auto center = 1.0L * 1000000.0L;
  auto values = std::vector<T>{};
  values.reserve(260);
  // A dense deterministic grid makes the type's input quantization visible.
  for (auto i = 0; i <= 256; ++i) {
    auto const t = -2.0L + 4.0L * static_cast<long double>(i) / 256.0L;
    values.push_back(static_cast<T>(center + t));
  }
  values.push_back(std::nextafter(static_cast<T>(center), T{0}));
  values.push_back(
      std::nextafter(static_cast<T>(center), static_cast<T>(center + 1.0L)));
  return unique_values(std::move(values));
}

template <typename T> [[nodiscard]] auto near_one_points() -> std::vector<T> {
  auto values = std::vector<T>{T{0}, T{-1}, T{0.5}, T{1}, T{2}};
  values.push_back(std::nextafter(T{1}, T{0}));
  values.push_back(std::nextafter(T{1}, T{2}));
  auto const largest_exponent = std::same_as<T, float> ? 26 : 52;
  for (auto exponent = 2; exponent <= largest_exponent; ++exponent) {
    auto const delta = std::ldexp(1.0L, -exponent);
    values.push_back(static_cast<T>(1.0L - delta));
    values.push_back(static_cast<T>(1.0L + delta));
  }
  return unique_values(std::move(values));
}

template <typename T, int N> [[nodiscard]] auto repeated_root_polynomial() {
  auto result = poly::polynomial_t<T, N>{};
  auto binomial = std::uint64_t{1};
  for (auto degree = 0; degree <= N; ++degree) {
    if (degree > 0)
      binomial = binomial * static_cast<std::uint64_t>(N - degree + 1) /
                 static_cast<std::uint64_t>(degree);
    auto const coefficient = (N - degree) % 2 == 0
                                 ? static_cast<long double>(binomial)
                                 : -static_cast<long double>(binomial);
    result[static_cast<std::size_t>(N - degree)] = static_cast<T>(coefficient);
  }
  return result;
}

template <typename T, int N>
[[nodiscard]] auto root_reference(T x) -> long double {
  auto const delta = static_cast<long double>(x) - 1.0L;
  auto result = 1.0L;
  for (auto i = 0; i < N; ++i)
    result *= delta;
  return result;
}

template <typename T, int N>
[[nodiscard]] auto root_condition(poly::polynomial_t<T, N> const &p, T x,
                                  long double reference) -> long double {
  auto power = 1.0L;
  auto sum = 0.0L;
  auto const argument = static_cast<long double>(x);
  for (auto degree = 0; degree <= N; ++degree) {
    sum +=
        std::abs(static_cast<long double>(p.coeff(degree))) * std::abs(power);
    power *= argument;
  }
  return reference == 0.0L ? infinity_value() : sum / std::abs(reference);
}

template <typename Algorithm, typename T, int N>
[[nodiscard]] auto root_value(Algorithm algorithm,
                              poly::polynomial_t<T, N> const &p, T x)
    -> long double {
  return static_cast<long double>(poly::evaluate(algorithm, p, x));
}

template <typename Algorithm, typename T, int N>
[[nodiscard]] auto root_error_bound(Algorithm algorithm,
                                    poly::polynomial_t<T, N> const &p, T x)
    -> long double {
  return static_cast<long double>(poly::error_bound(algorithm, p, std::abs(x)));
}

template <typename T, int N, typename Algorithm>
auto write_root_rows(std::ostream &out, std::string_view algorithm_name,
                     Algorithm algorithm) -> void {
  auto const p = repeated_root_polynomial<T, N>();
  for (auto const x : root_points<T>()) {
    auto const reference = root_reference<T, N>(x);
    auto const floor =
        64.0L * numeric_limits<long double>::epsilon() * std::abs(reference);
    auto const raw = root_value(algorithm, p, x);
    auto const result = compare(raw, reference, floor);
    out << N << ',' << type_name<T>() << ',' << algorithm_name << ',' << x
        << ',' << static_cast<long double>(x) - 1.0L << ',' << raw << ','
        << reference << ',' << result.absolute_error << ','
        << result.relative_error << ',' << result.scaled_forward_error << ','
        << root_condition(p, x, reference) << ','
        << root_error_bound(algorithm, p, x) << ',' << floor << ','
        << (result.relative_error_status == 0.0L ? "undefined_at_zero"
                                                 : "defined")
        << ",evaluation_bound_only\n";
  }
}

template <typename T, int N>
auto write_centered_root_rows(std::ostream &out) -> void {
  auto centered = poly::polynomial_t<T, N>{};
  centered[0] = T{1};
  for (auto const x : root_points<T>()) {
    auto const y = x - T{1};
    auto const reference = root_reference<T, N>(x);
    auto const floor =
        64.0L * numeric_limits<long double>::epsilon() * std::abs(reference);
    auto const raw =
        static_cast<long double>(poly::evaluate(poly::horner, centered, y));
    auto const result = compare(raw, reference, floor);
    auto const condition = reference == 0.0L ? infinity_value() : 1.0L;
    auto const bound = static_cast<long double>(
        poly::error_bound(poly::horner, centered, std::abs(y)));
    out << N << ',' << type_name<T>() << ",centered_horner," << x << ','
        << static_cast<long double>(x) - 1.0L << ',' << raw << ',' << reference
        << ',' << result.absolute_error << ',' << result.relative_error << ','
        << result.scaled_forward_error << ',' << condition << ',' << bound
        << ',' << floor << ','
        << (result.relative_error_status == 0.0L ? "undefined_at_zero"
                                                 : "defined")
        << ",evaluation_bound_only\n";
  }
}

template <typename T, int N>
auto write_root_dataset(std::ostream &out) -> void {
  write_root_rows<T, N>(out, "horner", poly::horner);
  write_root_rows<T, N>(out, "estrin", poly::estrin);
  write_root_rows<T, N>(out, "dorn2", poly::dorn<2>);
  write_root_rows<T, N>(out, "compensated", poly::compensated);
  write_centered_root_rows<T, N>(out);
}

template <typename T> [[nodiscard]] constexpr auto shifted_form() {
  constexpr auto center = static_cast<T>(1000000.0L);
  constexpr auto nodes =
      std::array{center - T{1}, center, center + T{1}, center + T{2}};
  constexpr auto values = std::array{T{-1}, T{1}, T{3}, T{11}};
  return poly::preprocess_newton(nodes, values);
}

template <typename T> [[nodiscard]] constexpr auto shifted_expanded() {
  constexpr auto form = shifted_form<T>();
  constexpr auto variable =
      poly::literal<static_cast<T>(1), static_cast<T>(0)>();
  return form(variable);
}

template <typename T> [[nodiscard]] auto shifted_reference(T x) -> long double {
  auto const t = static_cast<long double>(x) - 1000000.0L;
  return 1.0L + t + t * t * t;
}

template <typename T>
[[nodiscard]] auto shifted_derivative_reference(T x) -> long double {
  auto const t = static_cast<long double>(x) - 1000000.0L;
  return 1.0L + 3.0L * t * t;
}

template <typename T>
[[nodiscard]] auto expanded_condition(auto const &expanded, T x,
                                      long double reference) -> long double {
  auto power = 1.0L;
  auto sum = 0.0L;
  auto const argument = static_cast<long double>(x);
  for (auto degree = 0; degree <= 3; ++degree) {
    sum += std::abs(static_cast<long double>(expanded.coeff(degree))) *
           std::abs(power);
    power *= argument;
  }
  return reference == 0.0L ? infinity_value() : sum / std::abs(reference);
}

template <typename T>
[[nodiscard]] auto
newton_condition(poly::newton_preprocessed_t<T, 3> const &form, T x,
                 long double reference) -> long double {
  auto product = 1.0L;
  auto sum = 0.0L;
  auto const argument = static_cast<long double>(x);
  for (auto order = 0; order <= 3; ++order) {
    auto const coefficient =
        static_cast<long double>(form.coefficients.coeff(3 - order));
    sum += std::abs(coefficient) * std::abs(product);
    if (order < 3)
      product *= argument - static_cast<long double>(form.nodes[order]);
  }
  return reference == 0.0L ? infinity_value() : sum / std::abs(reference);
}

template <typename T> [[nodiscard]] auto shifted_floor(T x) -> long double {
  auto const t = static_cast<long double>(x) - 1000000.0L;
  auto const scale = 1.0L + std::abs(t) + std::abs(t * t * t);
  return 64.0L * numeric_limits<long double>::epsilon() * std::max(1.0L, scale);
}

template <typename T>
auto write_newton_row(std::ostream &out, std::string_view method,
                      long double raw, long double reference,
                      long double condition, long double bound, T x,
                      long double derivative = nan_value(),
                      std::string_view derivative_status = "unsupported")
    -> void {
  auto const floor = shifted_floor(x);
  auto const result = compare(raw, reference, floor);
  auto const derivative_reference = shifted_derivative_reference(x);
  auto const derivative_result =
      compare(derivative, derivative_reference, floor);
  out << 3 << ',' << type_name<T>() << ',' << method << ',' << x << ','
      << static_cast<long double>(x) - 1000000.0L << ',' << raw << ','
      << reference << ',' << result.absolute_error << ','
      << result.relative_error << ',' << result.scaled_forward_error << ','
      << condition << ',' << bound << ',' << floor << ',' << derivative << ','
      << derivative_reference << ',' << derivative_result.absolute_error << ','
      << derivative_result.relative_error << ',' << derivative_status << ','
      << (method == "newton_native" || method == "expanded_horner" ||
                  method == "expanded_estrin"
              ? "evaluation_bound_only"
              : "no_derivative_or_bound")
      << ','
      << (result.relative_error_status == 0.0L ? "undefined_at_zero"
                                               : "defined")
      << "\n";
}

template <typename T> auto write_newton_dataset(std::ostream &out) -> void {
  // Fixed nodes and values are converted to T before interpolation.  The
  // reference remains the exact shifted cubic at the rounded input x.
  auto const form = shifted_form<T>();
  auto const expanded = shifted_expanded<T>();
  for (auto const x : shifted_points<T>()) {
    auto const reference = shifted_reference(x);
    auto const d = poly::dual<T>{T{1}, x};
    auto const native_jet = form(d);
    auto const horner_jet = poly::evaluate(poly::horner, expanded, d);
    auto const estrin_jet = poly::evaluate(poly::estrin, expanded, d);
    auto const native_bound = static_cast<long double>(
        poly::error_bound(poly::newton, form, std::abs(x)));
    auto const horner_bound = static_cast<long double>(
        poly::error_bound(poly::horner, expanded, std::abs(x)));
    auto const estrin_bound = static_cast<long double>(
        poly::error_bound(poly::estrin, expanded, std::abs(x)));
    auto const native_value =
        static_cast<long double>(native_jet.template derivative<0>());
    auto const horner_value =
        static_cast<long double>(horner_jet.template derivative<0>());
    auto const estrin_value =
        static_cast<long double>(estrin_jet.template derivative<0>());
    auto const newton_cond = newton_condition(form, x, reference);
    auto const expanded_cond = expanded_condition(expanded, x, reference);
    write_newton_row(
        out, "newton_native", native_value, reference, newton_cond,
        native_bound, x,
        static_cast<long double>(native_jet.template derivative<1>()),
        "defined");
    write_newton_row(
        out, "expanded_horner", horner_value, reference, expanded_cond,
        horner_bound, x,
        static_cast<long double>(horner_jet.template derivative<1>()),
        "defined");
    write_newton_row(
        out, "expanded_estrin", estrin_value, reference, expanded_cond,
        estrin_bound, x,
        static_cast<long double>(estrin_jet.template derivative<1>()),
        "defined");

    auto const compensated_value = static_cast<long double>(
        poly::evaluate(poly::compensated, expanded, x));
    write_newton_row(out, "expanded_compensated", compensated_value, reference,
                     expanded_cond, nan_value(), x);
  }
}

template <int Terms, typename T>
[[nodiscard]] auto geometric_reference(T x) -> long double {
  auto sum = 0.0L;
  auto power = 1.0L;
  auto const argument = static_cast<long double>(x);
  for (auto i = 0; i < Terms; ++i) {
    sum += power;
    power *= argument;
  }
  return sum;
}

template <int Terms, typename T>
[[nodiscard]] auto geometric_reference_floor(T x) -> long double {
  auto sum_abs = 0.0L;
  auto power = 1.0L;
  auto const argument = static_cast<long double>(x);
  for (auto i = 0; i < Terms; ++i) {
    sum_abs += std::abs(power);
    power *= argument;
  }
  return 2.0L * static_cast<long double>(Terms) *
         numeric_limits<long double>::epsilon() * sum_abs;
}

template <int Terms, typename T>
[[nodiscard]] auto geometric_condition(T x, long double reference)
    -> long double {
  auto sum_abs = 0.0L;
  auto power = 1.0L;
  auto const argument = static_cast<long double>(x);
  for (auto i = 0; i < Terms; ++i) {
    sum_abs += std::abs(power);
    power *= argument;
  }
  return reference == 0.0L ? infinity_value() : sum_abs / std::abs(reference);
}

template <int Terms, typename T>
[[nodiscard]] auto geometric_value(T x) -> long double {
  return static_cast<long double>(poly::geometric_sum<Terms>(x));
}

template <int Terms, typename T>
[[nodiscard]] auto quotient_value(T x) -> long double {
  auto power = T{1};
  for (auto i = 0; i < Terms; ++i)
    power *= x;
  return static_cast<long double>((power - T{1}) / (x - T{1}));
}

template <int Terms, typename T>
[[nodiscard]] auto horner_value(T x) -> long double {
  auto p = poly::polynomial_t<T, Terms - 1>{};
  for (auto &coefficient : p)
    coefficient = T{1};
  return static_cast<long double>(poly::evaluate(poly::horner, p, x));
}

template <int Terms, typename T>
auto write_geometric_rows(std::ostream &out, std::string_view method, T x,
                          long double reference, long double condition,
                          long double raw, long double bound) -> void {
  auto const floor = geometric_reference_floor<Terms>(x);
  auto const result = compare(raw, reference, floor);
  out << Terms << ',' << type_name<T>() << ',' << method << ',' << x << ','
      << raw << ',' << reference << ',' << result.absolute_error << ','
      << result.relative_error << ',' << result.scaled_forward_error << ','
      << condition << ',' << bound << ',' << floor << ','
      << (method == "horner" ? "evaluation_bound_only" : "not_available") << ','
      << (result.relative_error_status == 0.0L ? "undefined_at_zero"
                                               : "defined")
      << "\n";
}

template <int Terms, typename T>
auto write_geometric_dataset(std::ostream &out) -> void {
  auto p = poly::polynomial_t<T, Terms - 1>{};
  for (auto &coefficient : p)
    coefficient = T{1};
  for (auto const x : near_one_points<T>()) {
    auto const reference = geometric_reference<Terms>(x);
    auto const condition = geometric_condition<Terms>(x, reference);
    auto const bound = static_cast<long double>(
        poly::error_bound(poly::horner, p, std::abs(x)));
    write_geometric_rows<Terms>(out, "geometric_sum", x, reference, condition,
                                geometric_value<Terms>(x), nan_value());
    write_geometric_rows<Terms>(out, "quotient", x, reference, condition,
                                quotient_value<Terms>(x), nan_value());
    write_geometric_rows<Terms>(out, "horner", x, reference, condition,
                                horner_value<Terms>(x), bound);
  }
}

[[nodiscard]] auto reference_checks() -> bool {
  // These checks deliberately use only the independent reference formulas;
  // they do not call any polygnition evaluation path.
  if (root_reference<double, 4>(0.0) != 1.0L)
    return false;
  if (root_reference<double, 4>(1.0) != 0.0L)
    return false;
  auto const next = std::nextafter(1.0, 2.0);
  if (!(root_reference<double, 16>(next) > 0.0L &&
        std::isfinite(root_reference<double, 16>(next))))
    return false;
  if (shifted_reference(1000000.0) != 1.0L ||
      shifted_reference(999998.0) != -9.0L ||
      shifted_reference(1000002.0) != 11.0L)
    return false;
  if (shifted_derivative_reference(1000000.0) != 1.0L ||
      shifted_derivative_reference(1000002.0) != 13.0L)
    return false;
  if (geometric_reference<64>(0.0) != 1.0L ||
      geometric_reference<64>(1.0) != 64.0L ||
      geometric_reference<256>(1.0) != 256.0L ||
      geometric_reference<64>(-1.0) != 0.0L)
    return false;
  return std::isfinite(
      geometric_reference<256>(static_cast<double>(std::nextafter(1.0, 2.0))));
}

auto write_metadata(std::filesystem::path const &directory) -> void {
  auto out = std::ofstream{directory / "metadata.csv"};
  out << "dataset,field,value\n";
  out << "all,source,benchmark/toolbox_accuracy.cpp\n";
  out << "all,compiler," << compiler_description() << '\n';
  out << "all,reference_precision,long double\n";
  out << "all,reference_digits," << numeric_limits<long double>::digits << '\n';
  out << "all,reference_max_digits10,"
      << numeric_limits<long double>::max_digits10 << '\n';
  out << "all,relative_error,NaN is emitted when reference is exactly zero\n";
  out << "all,scaled_forward_error,abs_error/"
         "max(abs(reference);reference_floor); zero denominator maps 0->0 and "
         "nonzero->inf\n";
  out << "all,reference_floor,root=64*epsLD*abs(reference); geometric="
         "2*Terms*epsLD*sum_abs_terms\n";
  out << "all,error_bound,public polygnition evaluation bound where "
         "available\n";
  out << "repeated_root,reference,(x-1)^degree evaluated in long double after "
         "x is rounded to row type\n";
  out << "repeated_root,condition_proxy,sum(abs(c_j*x^j))/abs(p(x)); infinity "
         "at root\n";
  out << "repeated_root,centered_horner,public Horner on y=x-1 and y^degree; "
         "condition proxy is one away from root\n";
  out << "repeated_root,promise_status,evaluation bound covers stored "
         "coefficients and evaluation only\n";
  out << "newton_shifted,reference,1+t+t^3 with t=(rounded x)-1000000 "
         "evaluated in long double\n";
  out << "newton_shifted,condition_proxy,basis term sum divided by reference; "
         "basis-specific\n";
  out << "newton_shifted,promise_status,expanded bound does not cover "
         "interpolation or coefficient conversion error\n";
  out << "geometric_sum,reference,long-double iterative sum of rounded x "
         "powers\n";
  out << "geometric_sum,condition_proxy,sum(abs(x^j))/abs(sum); infinity at "
         "zero reference\n";
  out << "geometric_sum,promise_status,quotient and geometric_sum have no "
         "public error bound in this dataset\n";
}

auto write_repeated_root(std::filesystem::path const &directory) -> void {
  auto out = std::ofstream{directory / "repeated_root.csv"};
  out << std::setprecision(numeric_limits<long double>::max_digits10);
  out << "# reference_precision=long double; x is rounded to row type before "
         "reference\n";
  out << "# reference=(x-1)^degree evaluated in factored form; no expanded "
         "cancellation in reference\n";
  out << "# "
         "scaled_forward_error=abs_error/max(abs(reference),reference_floor); "
         "root reference_floor=64*epsLD*abs(reference); exact zero uses "
         "0->0 and nonzero->inf; relative_error is undefined_at_zero\n";
  out << "# error_bound is polygnition's evaluation-only bound for the stored "
         "polynomial\n";
  out << "degree,type,algorithm,x,delta,raw_value,reference,abs_error,relative_"
         "error,scaled_forward_error,condition_proxy,error_bound,reference_"
         "floor,relative_error_status,promise_status\n";
  write_root_dataset<float, 4>(out);
  write_root_dataset<float, 8>(out);
  write_root_dataset<float, 16>(out);
  write_root_dataset<double, 4>(out);
  write_root_dataset<double, 8>(out);
  write_root_dataset<double, 16>(out);
}

auto write_newton(std::filesystem::path const &directory) -> void {
  auto out = std::ofstream{directory / "newton_shifted.csv"};
  out << std::setprecision(numeric_limits<long double>::max_digits10);
  out << "# reference_precision=long double; x is rounded to row type before t "
         "is formed\n";
  out << "# reference=1+t+t^3; retained Newton and expanded monomial "
         "representations share this reference\n";
  out << "# expanded error_bound is evaluation-only for rounded expanded "
         "coefficients; it is not an end-to-end interpolation bound\n";
  out << "# derivative columns use Taylor duals where the public algorithm "
         "supports them; compensated derivative is unsupported\n";
  out << "degree,type,method,x,t,raw_value,reference,abs_error,relative_error,"
         "scaled_forward_error,condition_proxy,error_bound,reference_floor,"
         "derivative_value,derivative_reference,derivative_abs_error,"
         "derivative_relative_error,derivative_status,promise_status,relative_"
         "error_status\n";
  write_newton_dataset<float>(out);
  write_newton_dataset<double>(out);
}

auto write_geometric_sum(std::filesystem::path const &directory) -> void {
  auto out = std::ofstream{directory / "geometric_sum.csv"};
  out << std::setprecision(numeric_limits<long double>::max_digits10);
  out << "# reference_precision=long double; x is rounded to row type before "
         "iterative reference\n";
  out << "# geometric_sum uses polygnition::geometric_sum; quotient is the "
         "direct (x^n-1)/(x-1) formula\n";
  out << "# "
         "scaled_forward_error=abs_error/max(abs(reference),reference_floor); "
         "geometric reference_floor=2*Terms*epsLD*sum_abs_terms; "
         "error_bound only applies to the Horner polynomial row\n";
  out << "terms,type,method,x,raw_value,reference,abs_error,relative_error,"
         "scaled_forward_error,condition_proxy,error_bound,reference_floor,"
         "promise_status,relative_error_status\n";
  write_geometric_dataset<64, float>(out);
  write_geometric_dataset<64, double>(out);
  write_geometric_dataset<256, float>(out);
  write_geometric_dataset<256, double>(out);
}

} // namespace

int main(int argc, char **argv) {
  if (!reference_checks()) {
    std::cerr << "independent reference checks failed\n";
    return 2;
  }
  auto const directory = std::filesystem::path{
      argc > 1 ? argv[1] : "output/toolbox-atlas/accuracy"};
  std::filesystem::create_directories(directory);
  write_metadata(directory);
  write_repeated_root(directory);
  write_newton(directory);
  write_geometric_sum(directory);
  std::cerr << "wrote deterministic accuracy datasets to " << directory << '\n';
}
