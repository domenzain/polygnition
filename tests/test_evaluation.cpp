#include <boost/ut.hpp>
#include <array>
#include <complex>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <polygnition/dev/helpers.hpp>
#include <polygnition/poly.hpp>
#include <polygnition/prepared.hpp>
#include <polygnition/taylor.hpp>

namespace poly = polygnition::polynomial;
namespace dev = polygnition::dev;
namespace ut = boost::ut;

namespace polygnition::test {
struct sentinel_algorithm {};
struct scalar_only_algorithm {};
// This callable accepts any argument. A packed call still returns one scalar.
struct constant_strategy {
  template <typename P, typename X>
  friend constexpr auto tag_invoke(poly::evaluate_t, constant_strategy,
                                   P const &, X const &) {
    if constexpr (polygnition::split_complex_like<X>)
      return polygnition::split_complex<double>{7., -3.};
    else
      return 7.;
  }
};
struct counting_prepare_algorithm {};
inline int prepare_count = 0;

template <typename Pack> struct opaque_pack {
  Pack value;
  constexpr void store(double *out) const { value.store(out); }
};

template <typename Pack> struct output_pack {
  Pack value;
  [[nodiscard]] static constexpr auto size() { return Pack::size(); }
  constexpr auto operator[](std::size_t i) const { return value[i]; }
  constexpr void store(double *out) const { value.store(out); }
};

template <typename Pack> struct runtime_pack : opaque_pack<Pack> {
  auto size() const { return Pack::size(); }
};

enum class output_kind { sized, opaque, runtime, narrow };
template <output_kind Kind = output_kind::sized> struct output_pack_strategy {
  std::size_t *packed_calls;

  template <typename P, typename X>
  friend constexpr auto tag_invoke(poly::evaluate_t, output_pack_strategy self,
                                   P const &p, X const &x) {
    auto const value = poly::evaluate(poly::horner, p, x);
    if constexpr (polygnition::simd_like<X>) {
      ++*self.packed_calls;
      if constexpr (Kind == output_kind::opaque)
        return opaque_pack{value};
      else if constexpr (Kind == output_kind::runtime)
        return runtime_pack<std::remove_cvref_t<decltype(value)>>{{value}};
      else if constexpr (Kind == output_kind::narrow) {
        polygnition::lanes<double, 2> result{};
        result[0] = value[0];
        result[1] = value[1];
        return result;
      } else {
        return output_pack{value};
      }
    } else if constexpr (polygnition::split_complex_like<X>) {
      if constexpr (polygnition::simd_like<typename X::value_type>) {
        ++*self.packed_calls;
        return polygnition::split_complex{output_pack{value.real}, output_pack{value.imag}};
      } else {
        return value;
      }
    } else {
      return value;
    }
  }
};

struct profile_sensitive_coefficient {
  double fallback{};

  [[nodiscard]] constexpr auto operator()(double x) const -> double {
    return fallback + x;
  }

  template <polygnition::target::profile Profile>
  [[nodiscard]] friend constexpr auto tag_invoke(
      polygnition::polynomial::evaluate_t,
      polygnition::polynomial::algorithm::tuned_t<Profile>,
      profile_sensitive_coefficient const &, double x) -> double {
    if constexpr (Profile == polygnition::target::profile::generic) {
      return 100.0 + x;
    } else if constexpr (Profile ==
                         polygnition::target::profile::x86_amd_zen3) {
      return 200.0 + x;
    } else {
      return 300.0 + x;
    }
  }
};

struct callable_only_coefficient {
  double offset{};

  [[nodiscard]] constexpr auto operator()(double x) const -> double {
    return offset + x;
  }
};

struct trait_only_outer {
  std::array<polygnition::polynomial::polynomial_t<double, 1>, 2> coefficients;
};

template <typename Coefficient, int Degree> struct indexed_subject {
  using coefficient_type = Coefficient;
  std::array<coefficient_type, static_cast<std::size_t>(Degree + 1)>
      coefficients;

  [[nodiscard]] constexpr auto coeff(int coefficient_degree) const noexcept
      -> coefficient_type {
    return coefficient_degree >= 0 && coefficient_degree <= Degree
               ? coefficients[static_cast<std::size_t>(Degree -
                                                       coefficient_degree)]
               : coefficient_type{};
  }

  [[nodiscard]] constexpr decltype(auto)
  operator[](std::size_t storage_index) const noexcept {
    return (coefficients[storage_index]);
  }

  [[nodiscard]] constexpr auto begin() const noexcept {
    return coefficients.begin();
  }

  [[nodiscard]] constexpr auto end() const noexcept {
    return coefficients.end();
  }

  [[nodiscard]] constexpr auto size() const noexcept {
    return coefficients.size();
  }
};

using indexed_outer =
    indexed_subject<polygnition::polynomial::polynomial_t<double, 1>, 1>;
using indexed_quadratic = indexed_subject<double, 2>;

constexpr auto quartic_data = poly::polynomial_t{2.0, -3.0, 4.0, -5.0, 6.0};
struct static_quartic : poly::static_poly<quartic_data> {
private:
  using poly::static_poly<quartic_data>::value;
};

struct read_only_line : poly::polynomial_t<double, 1> {
  constexpr read_only_line() : polynomial_t{3., 1.} {}
  read_only_line(read_only_line const &) = delete;
};

template <typename P, typename X>
[[nodiscard]] constexpr auto tag_invoke(polygnition::polynomial::evaluate_t,
                                        sentinel_algorithm, P const &p,
                                        X const &x) {
  return polygnition::polynomial::evaluate(polygnition::polynomial::horner, p,
                                           x) + 1.0;
}

template <typename P>
[[nodiscard]] constexpr auto tag_invoke(polygnition::polynomial::evaluate_t,
                                        scalar_only_algorithm, P const &p,
                                        double x) {
  return polygnition::polynomial::evaluate(polygnition::polynomial::horner, p,
                                           x) + 2.0;
}
} // namespace polygnition::test

namespace polygnition::polynomial {
template <>
struct polynomial_subject_traits<polygnition::test::trait_only_outer>
    : polynomial_subject_defaults<polynomial_t<double, 1>, 1,
                                  storage_category::runtime> {
  template <int Degree>
  [[nodiscard]] static constexpr decltype(auto)
  coefficient(polygnition::test::trait_only_outer const &p) {
    return (p.coefficients[static_cast<std::size_t>(1 - Degree)]);
  }

  [[nodiscard]] static constexpr decltype(auto)
  coefficient(polygnition::test::trait_only_outer const &p, int degree) {
    return (p.coefficients[static_cast<std::size_t>(1 - degree)]);
  }
};

template <typename Coefficient, int Degree>
struct polynomial_subject_traits<
    polygnition::test::indexed_subject<Coefficient, Degree>>
    : polynomial_subject_defaults<Coefficient, Degree,
                                  storage_category::runtime> {};

template <> struct polynomial_subject_traits<polygnition::test::static_quartic>
    : polynomial_subject_defaults<double, 4, storage_category::static_pack> {
  static consteval auto static_polynomial() { return polygnition::test::quartic_data; }
};
template <> struct polynomial_subject_traits<polygnition::test::read_only_line>
    : polynomial_subject_defaults<double, 1, storage_category::runtime> {};

template <> struct evaluation_scheme<polygnition::test::counting_prepare_algorithm> {
  using scheme_marker = void;

  template <typename P>
    requires detail::coefficient_polynomial_subject<std::remove_cvref_t<P>>
  [[nodiscard]] static constexpr decltype(auto)
  prepare(polygnition::test::counting_prepare_algorithm, P &&p) {
    ++polygnition::test::prepare_count;
    return std::forward<P>(p);
  }

  template <typename P, typename Var>
  using compute_type =
      detail::coefficient_embedding_t<detail::polynomial_coefficient_t<P>, Var>;

  template <typename Compute, typename P, typename Var>
    requires detail::horner_evaluable_at<P, Var>
  [[nodiscard]] static constexpr auto eval(P const &p, Var const &x) {
    return evaluation_scheme<algorithm::horner_t>::template eval<Compute>(p, x);
  }
};
} // namespace polygnition::polynomial

namespace {
// Record which powers of the argument appear as multiply-add factors.
struct factor_trace {
  unsigned power;
  unsigned factors;

  constexpr factor_trace(unsigned exponent = 0, unsigned used = 0)
      : power(exponent), factors(used) {}

  friend constexpr auto operator+(factor_trace a, factor_trace b) -> factor_trace {
    return {0, a.factors | b.factors};
  }
  friend constexpr auto operator*(factor_trace a, factor_trace b) -> factor_trace {
    return {a.power + b.power, a.factors | b.factors};
  }
  friend constexpr auto tag_invoke(polygnition::fma_t, factor_trace a,
                                   factor_trace factor, factor_trace b) -> factor_trace {
    return {0, a.factors | factor.factors | b.factors | (1u << factor.power)};
  }
};

constexpr polygnition::test::static_quartic static_view{};
static_assert(poly::evaluate(poly::horner, static_view, 2.) == 20.);
static_assert(poly::evaluate(poly::automatic, static_view, 2.) == 20.);
constexpr polygnition::test::read_only_line line_view{};
static_assert(poly::differentiate(line_view) == poly::literal<3.>());
static_assert(-line_view == poly::literal<-3., -1.>());

using batch_contract_poly = decltype(poly::literal<1.0, -2.0, 3.0>());
using batch_input = std::array<double, 3>;
using batch_output = std::array<double, 3>;

template <typename Out>
concept can_batch_evaluate_to = requires(batch_contract_poly p,
                                         batch_input const xs, Out &&out) {
  poly::evaluate(poly::horner, p, xs, std::forward<Out>(out));
};

template <typename Out>
concept can_batch_evaluate_span_to =
    requires(batch_contract_poly p, batch_input const xs, Out &&out) {
      poly::evaluate(poly::horner, p,
                     std::span<double const>{xs.data(), xs.size()},
                     std::forward<Out>(out));
    };

template <typename OutReal, typename OutImag>
concept can_split_batch_evaluate_to =
    requires(batch_contract_poly p, batch_input const real,
             batch_input const imag, OutReal &&out_real, OutImag &&out_imag) {
      poly::evaluate(poly::automatic, p, real, imag,
                     std::forward<OutReal>(out_real),
                     std::forward<OutImag>(out_imag));
    };

template <typename Algorithm, typename OutReal, typename OutImag>
concept can_explicit_split_batch_evaluate_to =
    requires(Algorithm algorithm, batch_contract_poly p, batch_input const real,
             batch_input const imag, OutReal &&out_real, OutImag &&out_imag) {
      poly::evaluate(algorithm, p, real, imag, std::forward<OutReal>(out_real),
                     std::forward<OutImag>(out_imag));
    };

template <typename OutReal, typename OutImag>
concept can_split_batch_evaluate_span_to =
    requires(batch_contract_poly p, batch_input const real,
             batch_input const imag, OutReal &&out_real, OutImag &&out_imag) {
      poly::evaluate(poly::automatic, p,
                     std::span<double const>{real.data(), real.size()},
                     std::span<double const>{imag.data(), imag.size()},
                     std::forward<OutReal>(out_real),
                     std::forward<OutImag>(out_imag));
    };

template <typename Out>
concept can_descriptor_batch_evaluate_to =
    requires(batch_contract_poly p, batch_input const xs, Out &&out) {
      poly::evaluate(poly::automatic, p, poly::batch_input(xs),
                     poly::batch_output(std::forward<Out>(out)));
    };

template <typename Out>
concept can_descriptor_batch_evaluate_span_to =
    requires(batch_contract_poly p, batch_input const xs, Out &&out) {
      poly::evaluate(poly::automatic, p,
                     poly::batch_input(
                         std::span<double const>{xs.data(), xs.size()}),
                     poly::batch_output(std::forward<Out>(out)));
    };

template <typename OutReal, typename OutImag>
concept can_descriptor_split_batch_evaluate_to =
    requires(batch_contract_poly p, batch_input const real,
             batch_input const imag, OutReal &&out_real, OutImag &&out_imag) {
      poly::evaluate(poly::automatic, p,
                     poly::split_complex_input(real, imag),
                     poly::split_complex_output(std::forward<OutReal>(out_real),
                                                std::forward<OutImag>(out_imag)));
    };

template <typename Algorithm, typename OutReal, typename OutImag>
concept can_explicit_descriptor_split_batch_evaluate_to =
    requires(Algorithm algorithm, batch_contract_poly p, batch_input const real,
             batch_input const imag, OutReal &&out_real, OutImag &&out_imag) {
      poly::evaluate(algorithm, p, poly::split_complex_input(real, imag),
                     poly::split_complex_output(std::forward<OutReal>(out_real),
                                                std::forward<OutImag>(out_imag)));
    };

template <typename X>
concept can_scalar_only_evaluate_with =
    requires(batch_contract_poly p, X x) {
      poly::evaluate(polygnition::test::scalar_only_algorithm{}, p, x);
    };

template <typename Preprocessed, typename X>
concept can_call_preprocessed =
    poly::automatically_evaluatable<Preprocessed, X>;

template <typename Preprocessed, typename X,
          polygnition::target::profile Profile>
concept can_call_preprocessed_with_profile = requires(Preprocessed pre, X x) {
  pre.template operator()<Profile>(x);
};

[[nodiscard]] consteval auto split_complex_soa_lane_round_trips() -> bool {
  using lane_t = polygnition::lanes<double, 3>;
  using split_lane_t = polygnition::split_complex<lane_t>;
  auto const real = std::array{1.0, -2.0, 3.5};
  auto const imag = std::array{-0.25, 0.75, 4.0};
  auto out_real = std::array<double, real.size()>{};
  auto out_imag = std::array<double, imag.size()>{};

  auto const packed = polygnition::detail::load_split_complex_soa<lane_t>(
      real.data(), imag.data());
  polygnition::detail::store_split_complex_soa(packed, out_real.data(),
                                               out_imag.data());

  return out_real == real && out_imag == imag;
}

struct unsupported_preprocessed_argument {};
struct fma_only_value {
  double value{};

  [[nodiscard]] friend constexpr auto operator-(fma_only_value x) noexcept {
    return fma_only_value{-x.value};
  }
};
struct fma_only_coeff {
  double value{};

  [[nodiscard]] constexpr operator fma_only_value() const noexcept {
    return {value};
  }
};
struct fma_only_var {
  double value{};
};
struct rvalue_only_lift_coeff {
  double value{};

  [[nodiscard]] constexpr operator double() && noexcept { return value + 10.0; }
};

[[nodiscard]] constexpr auto operator*(fma_only_coeff coeff,
                                       fma_only_var x) noexcept
    -> fma_only_value {
  return {coeff.value * x.value};
}

[[nodiscard]] constexpr auto operator+(double, rvalue_only_lift_coeff const &c)
    -> double {
  return c.value;
}

auto operator*(fma_only_value, fma_only_var) -> fma_only_value = delete;

[[nodiscard]] constexpr auto tag_invoke(polygnition::fma_t, fma_only_value a,
                                        fma_only_var x,
                                        fma_only_value c) noexcept
    -> fma_only_value {
  return {a.value * x.value + c.value};
}

[[nodiscard]] constexpr auto tag_invoke(polygnition::fma_t, fma_only_value a,
                                        fma_only_value b,
                                        fma_only_value c) noexcept
    -> fma_only_value {
  return {a.value * b.value + c.value};
}

static_assert(requires(fma_only_value accum, fma_only_var const &raw,
                       fma_only_coeff const &coeff) {
  poly::detail::fma_step<fma_only_value>(accum, raw, coeff);
});
static_assert(std::same_as<
              decltype(poly::detail::eval_variable<fma_only_value,
                                                   fma_only_coeff>(
                  std::declval<fma_only_var const &>())),
              fma_only_var>);
static_assert(
    poly::detail::coefficient_liftable_to<double, rvalue_only_lift_coeff>);
static_assert(poly::detail::lift_coefficient<double>(
                  rvalue_only_lift_coeff{7.0}) == 7.0);
constexpr auto complex_fma_result = polygnition::fma(
    std::complex<double>{0.75, -1.25}, std::complex<double>{-2.0, 0.625},
    std::complex<double>{3.5, -0.875});
static_assert(complex_fma_result == std::complex<double>{2.78125, 2.09375});
static_assert(polygnition::fma(std::complex<double>{0.75, -1.25}, -2.0,
                               std::complex<double>{3.5, -0.875}) ==
              std::complex<double>{2.0, 1.625});
constexpr auto extensible_complex_fma = polygnition::fma(
    std::complex<fma_only_value>{{1.0}, {2.0}},
    std::complex<fma_only_value>{{3.0}, {4.0}},
    std::complex<fma_only_value>{{5.0}, {6.0}});
static_assert(extensible_complex_fma.real().value == 0.0);
static_assert(extensible_complex_fma.imag().value == 16.0);

static_assert(!can_batch_evaluate_to<batch_output &>);
static_assert(can_batch_evaluate_span_to<std::span<double>>);
static_assert(!can_batch_evaluate_to<batch_output>);
static_assert(can_descriptor_batch_evaluate_to<batch_output &>);
static_assert(can_descriptor_batch_evaluate_span_to<std::span<double>>);
static_assert(!can_descriptor_batch_evaluate_to<batch_output>);
static_assert(!can_split_batch_evaluate_to<batch_output &, batch_output &>);
static_assert(
    can_split_batch_evaluate_span_to<std::span<double>, std::span<double>>);
static_assert(can_descriptor_split_batch_evaluate_to<batch_output &,
                                                     batch_output &>);
static_assert(split_complex_soa_lane_round_trips());
static_assert(!can_split_batch_evaluate_to<batch_output, batch_output &>);
static_assert(!can_split_batch_evaluate_to<batch_output &, batch_output>);
static_assert(!can_descriptor_split_batch_evaluate_to<batch_output,
                                                      batch_output &>);
static_assert(!can_descriptor_split_batch_evaluate_to<batch_output &,
                                                      batch_output>);
static_assert(!can_explicit_split_batch_evaluate_to<
              poly::algorithm::horner_t, batch_output &, batch_output &>);
static_assert(!can_explicit_split_batch_evaluate_to<
              poly::algorithm::knuth_t, batch_output &, batch_output &>);
static_assert(can_explicit_descriptor_split_batch_evaluate_to<
              poly::algorithm::horner_t, batch_output &, batch_output &>);
static_assert(can_explicit_descriptor_split_batch_evaluate_to<
              poly::algorithm::knuth_t, batch_output &, batch_output &>);
static_assert(!can_explicit_split_batch_evaluate_to<
              poly::algorithm::horner_t, batch_output, batch_output &>);
static_assert(!can_scalar_only_evaluate_with<polygnition::lanes<double, 4>>);
static_assert(can_call_preprocessed<poly::motzkin_preprocessed_t<double>,
                                    double>);
static_assert(can_call_preprocessed_with_profile<
              poly::motzkin_preprocessed_t<double>, double,
              polygnition::target::profile::generic>);
static_assert(!can_call_preprocessed<poly::motzkin_preprocessed_t<double>,
                                     unsupported_preprocessed_argument>);
} // namespace

int main() {
  ut::test("Horner honors the point domain's multiply-add") = [] {
    constexpr auto p = poly::polynomial_t<factor_trace, 1>{};
    constexpr auto x = factor_trace{1};
    static_assert(p(x).factors == (1u << 1));
  };

  ut::test("horner_int") = [] {
    // p(x) = 1·x³ + 2·x² + 3·x + 4
    // coefficients c₃..c₀ = {1,2,3,4}
    constexpr auto N = 3;
    auto const p = dev::iota_poly<int, N>(); // {1,2,3,4} ≡ c₃..c₀
    auto const x = 5;
    auto const x2 = x * x;  // x²
    auto const x3 = x2 * x; // x³
    auto const expected = 1 * x3 + 2 * x2 + 3 * x + 4;
    auto const got = poly::evaluate(poly::horner, p, x);
    ut::expect(got == expected);
  };

  ut::test("horner_double") = [] {
    // p(x) = 1·x⁵ + 2·x⁴ + 3·x³ + 4·x² + 5·x + 6
    // coefficients c₅..c₀ = {1,2,3,4,5,6}
    constexpr auto N = 5;
    auto const p = dev::iota_poly<double, N>(); // {1,2,3,4,5,6} ≡ c₅..c₀
    auto const x = 1.25;
    auto const x2 = x * x;  // x²
    auto const x3 = x2 * x; // x³
    auto const x4 = x3 * x; // x⁴
    auto const x5 = x4 * x; // x⁵
    auto const expected =
        1.0 * x5 + 2.0 * x4 + 3.0 * x3 + 4.0 * x2 + 5.0 * x + 6.0;
    auto const got = poly::evaluate(poly::horner, p, x);
    ut::expect(ut::approx(got, expected, 1e-12));
  };

  ut::test("horner_dispatches_on_raw_fma_contract") = [] {
    auto const p = poly::polynomial_t<fma_only_coeff, 2>{
        fma_only_coeff{2.0}, fma_only_coeff{-3.0}, fma_only_coeff{4.0}};
    auto const got = poly::evaluate(poly::horner, p, fma_only_var{3.0});

    ut::expect(got.value == 13.0);
  };

  ut::test("dorn_int") = [] {
    constexpr auto N = 7;
    auto const p = dev::iota_poly<int, N>();
    auto const x = 3;
    auto const expected = poly::evaluate(poly::horner, p, x);
    auto const got = poly::evaluate(poly::dorn<3>, p, x);
    ut::expect(got == expected);
  };

  ut::test("dorn_double") = [] {
    constexpr auto N = 12;
    auto const p = dev::iota_poly<double, N>();
    auto const x = 0.75;
    auto const expected = poly::evaluate(poly::horner, p, x);
    auto const got = poly::evaluate(poly::dorn<4>, p, x);
    ut::expect(ut::approx(got, expected, 1e-12));
  };

  ut::test("dorn_k_larger_than_degree") = [] {
    constexpr auto N = 3;
    auto const p = dev::iota_poly<double, N>();
    auto const x = 1.125;
    auto const expected = poly::evaluate(poly::horner, p, x);
    auto const got = poly::evaluate(poly::dorn<8>, p, x);
    constexpr auto line = poly::literal<1.0, 0.0>();
    static_assert(poly::evaluate(poly::dorn<4>, line, 1e200) == 1e200);
    ut::expect(ut::approx(got, expected, 1e-12));
  };

  ut::test("motzkin_preprocessed_double") = [] {
    // p(x) = 1·x⁴ + 2·x³ + 3·x² + 4·x + 5
    constexpr auto N = 4;
    auto const p = dev::iota_poly<double, N>(); // {1,2,3,4,5} ≡ c₄..c₀
    auto const x = 1.25;
    auto const expected = poly::evaluate(poly::horner, p, x);
    auto const pre = poly::preprocess_motzkin(p);
    auto const got = poly::evaluate(poly::motzkin, pre, x);
    ut::expect(ut::approx(got, expected, 1e-12));
  };

  ut::test("motzkin_static_pack_uses_same_value") = [] {
    constexpr auto p = poly::literal<1.0, 2.0, 3.0, 4.0, 5.0>();
    auto const x = 1.25;
    auto const expected = poly::evaluate(poly::horner, p, x);
    auto const got = p(x);
    ut::expect(ut::approx(got, expected, 1e-12));
  };

  ut::test("motzkin_handles_non_monic_coefficients") = [] {
    constexpr auto p = poly::literal<2.0, -5.0, 7.0, -11.0, 13.0>();
    auto const xs = std::array{-2.0, -0.5, 0.0, 0.75, 3.0};
    for (auto const x : xs) {
      auto const expected = poly::evaluate(poly::horner, p, x);
      auto const pre = poly::preprocess_motzkin(p);
      auto const got = poly::evaluate(poly::motzkin, pre, x);
      ut::expect(ut::approx(got, expected, 1e-10));
    }
  };

  ut::test("motzkin_rejects_zero_leading_coefficient") = [] {
    auto const p = poly::polynomial_t{0.0, 1.0, -2.0, 3.0, -4.0};
    auto preprocess_threw = false;
    auto evaluate_threw = false;

    try {
      (void)poly::preprocess_motzkin(p);
    } catch (std::invalid_argument const &) {
      preprocess_threw = true;
    }
    try {
      (void)poly::evaluate(poly::motzkin, p, 0.25);
    } catch (std::invalid_argument const &) {
      evaluate_threw = true;
    }

    ut::expect(preprocess_threw);
    ut::expect(evaluate_threw);
  };

  ut::test("Dorn folds each residue class at the stride power") = [] {
    constexpr auto p = poly::polynomial_t<factor_trace, 15>{};
    constexpr auto x = factor_trace{1};
    static_assert(poly::evaluate(poly::dorn<4>, p, x).factors == (1u << 4));
  };

  ut::test("dorn_uses_degree_residue_classes") = [] {
    constexpr auto p = poly::literal<2.0, -3.0, 5.0, -7.0, 11.0, -13.0,
                                     17.0, -19.0, 23.0, -29.0, 31.0,
                                     -37.0, 41.0>();
    auto const x = -0.625;
    auto const x2 = x * x;
    auto const x3 = x2 * x;
    auto const y = x2 * x2;
    auto const p0 = ((2.0 * y + 11.0) * y + 23.0) * y + 41.0;
    auto const p1 = ((-7.0 * y - 19.0) * y - 37.0) * x;
    auto const p2 = ((5.0 * y + 17.0) * y + 31.0) * x2;
    auto const p3 = ((-3.0 * y - 13.0) * y - 29.0) * x3;
    auto const got = poly::evaluate(poly::dorn<4>, p, x);
    ut::expect(ut::approx(got, p0 + p1 + p2 + p3, 1e-12));
    ut::expect(ut::approx(got, poly::evaluate(poly::horner, p, x), 1e-12));
  };

  ut::test("dorn_taylor_argument_matches_horner") = [] {
    constexpr auto square = poly::literal<1., 0., 0.>();
    constexpr auto wide = poly::dual<float>{1.f, 0x1p80f};
    constexpr auto from_square = poly::evaluate(poly::dorn<2>, square, wide);
    static_assert(from_square.coeff(0) == 0x1p160 && from_square.coeff(1) == 0x1p81);

    auto constexpr p = poly::literal<4.0, -3.0, 2.0, -1.0>();
    auto constexpr x = poly::dual<double>{1.0, 2.0};
    auto constexpr got = poly::evaluate(poly::dorn<2>, p, x);
    auto constexpr expected = poly::evaluate(poly::horner, p, x);

    static_assert(got == expected);
    static_assert(got.derivative<0>() == 23.0);
    static_assert(got.derivative<1>() == 38.0);
  };

  ut::test("automatic_mid_degree_matches_horner_value") = [] {
    constexpr auto p = poly::literal<1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0,
                                     -8.0, 9.0, -10.0, 11.0, -12.0, 13.0,
                                     -14.0, 15.0, -16.0, 17.0>();
    auto const x = -0.71875;
    auto const got = p(x);
    ut::expect(ut::approx(got, poly::evaluate(poly::horner, p, x), 1e-12));
  };

  ut::test("automatic_high_degree_matches_horner_value") = [] {
    constexpr auto p = poly::literal<1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0,
                                     -8.0, 9.0, -10.0, 11.0, -12.0, 13.0,
                                     -14.0, 15.0, -16.0, 17.0, -18.0, 19.0>();
    auto const x = 0.8125;
    auto const got = p(x);
    ut::expect(ut::approx(got, poly::evaluate(poly::horner, p, x), 1e-12));
  };

  ut::test("knuth_iota_double_complex") = [] {
    // p(z) = 1·z³ + 2·z² + 3·z + 4
    // coefficients c₃..c₀ = {1,2,3,4}
    constexpr auto N = 3;
    auto const p = dev::iota_poly<double, N>(); // {1,2,3,4} ≡ c₃..c₀
    auto const z = std::complex<double>{1.2, -0.7};
    auto const z2 = z * z;  // z²
    auto const z3 = z2 * z; // z³
    auto const expected = 1.0 * z3 + 2.0 * z2 + 3.0 * z + 4.0;
    auto const got = poly::evaluate(poly::knuth, p, z);
    ut::expect(ut::approx(got.real(), expected.real(), 1e-12));
    ut::expect(ut::approx(got.imag(), expected.imag(), 1e-12));
  };

  ut::test("multivariate") = [] {
    // q(t) = 1·t² + 2·t + 3
    // g(y,t) = q(t)·y² + q(t)·y + q(t) = q(t)·(y² + y + 1)
    constexpr auto M = 2;
    auto const q = dev::iota_poly<double, M>(); // {1,2,3} ≡ c₂..c₀
    auto const g = poly::polynomial_t{q, q, q}; // degree-2 in y with coeffs q(t)
    auto const t = 0.75;
    auto const y = -1.1;
    auto const q_t = (1.0 * (t * t)) + (2.0 * t) + 3.0; // q(t) = 1·t² + 2·t + 3
    auto const expected = q_t * (y * y + y + 1.0);      // q(t)·(y² + y + 1)
    auto const got = poly::evaluate(poly::multivariate_horner, g, y, t);
    ut::expect(ut::approx(got, expected, 1e-12));
  };

  ut::test("coefficient subjects expose indexed storage") = [] {
    using subject = polygnition::test::indexed_outer;
    using quadratic_subject = polygnition::test::indexed_quadratic;
    using trait_only_subject = polygnition::test::trait_only_outer;
    using coefficient = poly::polynomial_t<double, 1>;
    constexpr auto p = subject{{coefficient{1.0, 2.0},
                                coefficient{1.0, 3.0}}};
    constexpr auto dense = poly::polynomial_t{coefficient{1.0, 2.0},
                                               coefficient{1.0, 3.0}};
    constexpr auto quadratic = quadratic_subject{{1.0, 2.0, 3.0}};

    static_assert(poly::detail::coefficient_polynomial_subject<subject>);
    static_assert(poly::detail::coefficient_polynomial_subject<subject &>);
    static_assert(
        poly::detail::coefficient_polynomial_subject<subject const &>);
    static_assert(std::ranges::random_access_range<subject const>);
    static_assert(p[0] == p.coeff(1));
    static_assert(p[1] == p.coeff(0));
    static_assert(p == dense);
    static_assert(poly::effective_degree(p) == 1);
    static_assert(poly::detail::polynomial_subject<trait_only_subject>);
    static_assert(
        !poly::detail::coefficient_polynomial_subject<trait_only_subject>);
    static_assert(poly::evaluatable<poly::algorithm::multivariate_horner_t,
                                    subject, double, double>);
    static_assert(poly::evaluatable<poly::algorithm::dorn_t<2>,
                                    quadratic_subject, double>);
    static_assert(
        !poly::evaluatable<poly::algorithm::multivariate_horner_t,
                           trait_only_subject, double, double>);
    static_assert(!poly::evaluatable<
                  poly::algorithm::tuned_t<
                      polygnition::target::profile::generic>,
                  trait_only_subject, double, double>);
    static_assert(poly::evaluatable<
                  poly::algorithm::tuned_t<
                      polygnition::target::profile::generic>,
                  subject, double, double>);
    static_assert(poly::evaluate(
                      poly::tuned<polygnition::target::profile::generic>, p,
                      4.0, 5.0) == 36.0);
    static_assert(poly::evaluate(poly::dorn<2>, quadratic, 4.0) == 27.0);
    static_assert(poly::error_bound(poly::multivariate_horner, p, 4.0, 5.0) ==
                  poly::error_bound(poly::multivariate_horner, dense, 4.0,
                                    5.0));
  };

  ut::test("degree-zero multivariate evaluation discards its outer argument") =
      [] {
        constexpr auto coefficient = poly::literal<2.0, 3.0>();
        constexpr auto constant_outer = poly::polynomial_t{coefficient};
        constexpr auto y = 0.5;
        constexpr auto expected = coefficient(y);
        auto const infinity = std::numeric_limits<double>::infinity();
        auto const nan = std::numeric_limits<double>::quiet_NaN();

        ut::expect(poly::evaluate(poly::multivariate_horner, constant_outer,
                                 infinity, y) == expected);
        ut::expect(poly::evaluate(poly::multivariate_horner, constant_outer,
                                 nan, y) == expected);
      };

  ut::test("multivariate context is its own recursive fixed point") = [] {
    using coefficient = polygnition::test::profile_sensitive_coefficient;
    constexpr auto p = poly::polynomial_t<coefficient, 0>{coefficient{7.0}};
    constexpr auto x = -0.5;
    constexpr auto y = 0.25;

    static_assert(poly::evaluate(
                      poly::tuned<polygnition::target::profile::generic>, p, x,
                      y) == 100.25);
    static_assert(poly::evaluate(
                      poly::tuned<
                          polygnition::target::profile::x86_amd_zen3>,
                      p, x, y) == 200.25);

    static_assert(std::same_as<
                  poly::selected_algorithm_t<decltype(p), double, double>,
                  std::remove_cvref_t<decltype(poly::automatic)>>);
    static_assert(poly::evaluate(poly::multivariate_horner, p, x, y) ==
                  poly::evaluate(poly::automatic, p, x, y));
  };

  ut::test("multivariate contexts retain callable coefficient fallback") = [] {
    using coefficient = polygnition::test::callable_only_coefficient;
    constexpr auto p = poly::polynomial_t<coefficient, 2>{
        coefficient{1.0}, coefficient{2.0}, coefficient{3.0}};

    static_assert(poly::evaluate(
                      poly::tuned<
                          polygnition::target::profile::x86_amd_zen3>,
                      p, 2.0, 0.5) == 14.5);
    static_assert(poly::evaluate(poly::multivariate_horner, p, 2.0, 0.5) ==
                  14.5);
  };

  ut::test("Estrin doubles the argument power at each pairing level") = [] {
    constexpr auto p = poly::polynomial_t<factor_trace, 15>{};
    constexpr auto x = factor_trace{1};
    constexpr auto powers = (1u << 1) | (1u << 2) | (1u << 4) | (1u << 8);
    static_assert(poly::evaluate(poly::estrin, p, x).factors == powers);
  };

  ut::test("estrin_static_pack_matches_horner") = [] {
    constexpr auto p = poly::literal<4.0, -3.0, 2.0, -1.0>();
    constexpr auto x = 2.0;

    static_assert(poly::evaluate(poly::estrin, p, x) ==
                  poly::evaluate(poly::horner, p, x));
  };

  ut::test("estrin_runtime_coefficients_match_horner") = [] {
    auto const p = poly::polynomial_t{1.0, -2.0, 3.0, -4.0, 5.0, -6.0};
    auto const xs = std::array{-2.0, -0.5, 0.0, 0.75, 3.0};

    for (auto const x : xs) {
      auto const got = poly::evaluate(poly::estrin, p, x);
      auto const expected = poly::evaluate(poly::horner, p, x);
      ut::expect(ut::approx(got, expected, 1e-12));
    }
  };

  ut::test("estrin_complex_matches_horner") = [] {
    auto const p = poly::polynomial_t{std::complex<double>{1.0, 2.0},
                                      std::complex<double>{-3.0, 0.5},
                                      std::complex<double>{4.0, -1.0},
                                      std::complex<double>{2.0, 0.0}};
    auto const z = std::complex<double>{0.25, -0.75};
    auto const got = poly::evaluate(poly::estrin, p, z);
    auto const expected = poly::evaluate(poly::horner, p, z);

    ut::expect(ut::approx(got.real(), expected.real(), 1e-12));
    ut::expect(ut::approx(got.imag(), expected.imag(), 1e-12));
  };

  ut::test("estrin_taylor_argument_matches_horner") = [] {
    constexpr auto square = poly::literal<1., 0., 0.>();
    constexpr auto wide = poly::dual<float>{1.f, 0x1p80f};
    constexpr auto from_square = poly::evaluate(poly::estrin, square, wide);
    static_assert(from_square.coeff(0) == 0x1p160 && from_square.coeff(1) == 0x1p81);

    auto constexpr p = poly::literal<4.0, -3.0, 2.0, -1.0>();
    auto constexpr x = poly::dual<double>{1.0, 2.0};
    auto constexpr got = poly::evaluate(poly::estrin, p, x);
    auto constexpr expected = poly::evaluate(poly::horner, p, x);

    static_assert(got == expected);
    static_assert(got.derivative<0>() == 23.0);
    static_assert(got.derivative<1>() == 38.0);
  };

  ut::test("horner_uint32_modular_degree4") = [] {
    constexpr auto N = 4;
    auto const p = poly::polynomial_t<uint32_t, N>{
        0xFFFFFFF0u, 0xABCDEF01u, 0x12345678u, 0x9ABCDEF0u, 0x1u};
    auto const x = 0xFFFFFFFEu;
    constexpr auto mod = uint64_t{1} << 32;
    auto const x64 = static_cast<uint64_t>(x);
    auto const expected = static_cast<uint32_t>(
        (((((uint64_t{0} * x64 + p[0]) * x64 + p[1]) * x64 + p[2]) * x64 +
          p[3]) *
             x64 +
         p[4]) %
        mod);
    auto const got = p(x);
    ut::expect(got == expected);
  };

  ut::test("batch_automatic_matches_scalar_horner") = [] {
    constexpr auto p = poly::literal<1.0, -3.0, 5.0, -7.0, 11.0, -13.0,
                                     17.0, -19.0, 23.0>();
    auto const xs = std::array{-1.0, -0.5, -0.25, 0.0, 0.25, 0.5,
                               0.75, 1.0, 1.25, 1.5, 1.75};
    auto out = std::array<double, xs.size()>{};

    auto const produced = poly::evaluate(poly::automatic, p,
                                         std::span<double const>{xs},
                                         std::span<double>{out});

    ut::expect(produced.size() == xs.size());
    for (auto i = std::size_t{}; i < xs.size(); ++i) {
      ut::expect(ut::approx(out[i], poly::evaluate(poly::horner, p, xs[i]),
                            1e-12));
    }
  };

  ut::test("batch_store_matches_result_width_and_destination") = [] {
    std::array<double, 17> xs{}, ys{};
    auto const p = poly::literal<1.0, 2.0>();
    (void)poly::evaluate(polygnition::test::constant_strategy{}, p,
                         poly::batch_input(xs), poly::batch_output(ys));
    ut::expect(std::ranges::all_of(ys, [](auto y) { return y == 7.; }));

    std::array<double, 17> real{}, imag{};
    (void)poly::evaluate(polygnition::test::constant_strategy{}, p,
                         poly::split_complex_input(xs, xs),
                         poly::split_complex_output(real, imag));
    ut::expect(std::ranges::all_of(real, [](auto y) { return y == 7.; }));
    ut::expect(std::ranges::all_of(imag, [](auto y) { return y == -3.; }));

    std::array<std::complex<double>, 17> complex_outputs{};
    (void)poly::evaluate(poly::horner, p, poly::batch_input(xs),
                         poly::batch_output(complex_outputs));
    ut::expect(std::ranges::all_of(complex_outputs,
                                   [](auto y) { return y == 2.; }));
  };

  ut::test("batch dispatch honors the extent of an output-only store") = [] {
    constexpr auto width = poly::detail::default_batch_lane_count<double>();
    std::array<double, 17> xs{}, ys{};
    for (std::size_t i = 0; i < xs.size(); ++i)
      xs[i] = static_cast<double>(i);
    auto packs = std::size_t{};
    auto const p = poly::literal<2.0, 1.0>();
    using enum polygnition::test::output_kind;
    auto check_extent = [&]<polygnition::test::output_kind Kind>() {
      packs = 0;
      ys.fill(-1.);
      (void)poly::evaluate(polygnition::test::output_pack_strategy<Kind>{&packs},
                           p, poly::batch_input(xs), poly::batch_output(ys));
      auto const expected_packs = width > 1 && (Kind != narrow || width == 2)
                                      ? xs.size() / width : 0;
      ut::expect(packs == expected_packs);
      for (std::size_t i = 0; i < xs.size(); ++i)
        ut::expect(ys[i] == 2.0 * xs[i] + 1.0);
    };
    check_extent.template operator()<sized>();
    check_extent.template operator()<opaque>();
    check_extent.template operator()<runtime>();
    check_extent.template operator()<narrow>();

    std::array<double, 17> imag{};
    packs = 0;
    (void)poly::evaluate(polygnition::test::output_pack_strategy<>{&packs}, p,
                         poly::split_complex_input(xs, xs),
                         poly::split_complex_output(ys, imag));
    ut::expect(packs == (width > 1 ? xs.size() / width : 0));
    for (std::size_t i = 0; i < xs.size(); ++i) {
      ut::expect(ys[i] == 2.0 * xs[i] + 1.0);
      ut::expect(imag[i] == 2.0 * xs[i]);
    }
  };

  ut::test("batch preserves every coefficient lane at every point") = [] {
    using vector = polygnition::lanes<double, 4>;
    using split = polygnition::split_complex<vector>;
    poly::polynomial_t<split, 1> p{};
    for (int j = 0; j < 4; ++j) {
      p[0].real[j] = j + 1;
      p[0].imag[j] = -(j + 1);
      p[1].real[j] = 10 + j;
      p[1].imag[j] = 40 - j;
    }
    static_assert(poly::selected_batch_t<decltype(p), double>::lanes == 1);
    std::array<double, 17> xs{};
    for (std::size_t i = 0; i < xs.size(); ++i)
      xs[i] = static_cast<double>(i + 1);
    auto const input = poly::batch_input(xs);
    auto const check = [&](auto evaluate) {
      std::array<split, 17> ys{};
      (void)evaluate(input, poly::batch_output(ys));
      for (std::size_t i = 0; i < xs.size(); ++i) {
        for (int j = 0; j < 4; ++j) {
          ut::expect(ys[i].real[j] == (j + 1) * xs[i] + 10 + j);
          ut::expect(ys[i].imag[j] == -(j + 1) * xs[i] + 40 - j);
        }
      }
    };
    check([&](auto in, auto out) { (void)poly::evaluate(poly::horner, p, in, out); });
    check([&](auto in, auto out) { (void)poly::evaluate(poly::automatic, p, in, out); });
    check(poly::prepare(poly::horner, p));
    check(poly::prepare(poly::automatic, p, poly::for_throughput_argument<double>));
  };

  ut::test("batch_descriptors_match_raw_spans") = [] {
    constexpr auto p = poly::literal<1.0, -3.0, 5.0, -7.0, 11.0>();
    auto const xs = std::array{-1.0, -0.5, 0.0, 0.5, 1.0};
    auto descriptor_out = std::array<double, xs.size()>{};
    auto span_out = std::array<double, xs.size()>{};

    auto const descriptor_result = poly::evaluate(
        poly::automatic, p, poly::batch_input(xs),
        poly::batch_output(descriptor_out));
    auto const span_result = poly::evaluate(poly::automatic, p,
                                            std::span<double const>{xs},
                                            std::span<double>{span_out});

    auto const empty = poly::evaluate(poly::automatic, p, std::span<double const>{},
                                      std::span<double>{});
    ut::expect(empty.empty());
    ut::expect(descriptor_result.size() == xs.size());
    ut::expect(span_result.size() == xs.size());
    for (auto i = std::size_t{}; i < xs.size(); ++i) {
      ut::expect(ut::approx(descriptor_out[i], span_out[i], 1e-12));
    }
  };

  ut::test("batch_automatic_mixed_precision_matches_scalar") = [] {
    constexpr auto p = poly::literal<1.0, -100000000.0, 100000000.0>();
    auto const xs = std::array{1.0F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F,
                               1.0F, 1.0F, 1.0F, 1.0F, 1.0F};
    auto out = std::array<float, xs.size()>{};

    auto const produced = poly::evaluate(poly::automatic, p,
                                         poly::batch_input(xs),
                                         poly::batch_output(out));

    ut::expect(produced.size() == xs.size());
    for (auto i = std::size_t{}; i < xs.size(); ++i) {
      auto const expected =
          static_cast<float>(poly::evaluate(poly::horner, p, xs[i]));
      ut::expect(out[i] == expected);
      ut::expect(out[i] == 1.0F);
    }
  };

  ut::test("complex_coefficients_evaluate_at_real_lanes") = [] {
    auto const p = poly::polynomial_t<std::complex<double>, 2>{
        std::complex<double>{1.0, -0.25}, std::complex<double>{-2.0, 0.5},
        std::complex<double>{3.0, -0.75}};
    auto const xs = std::array{-1.0F, -0.25F, 0.5F, 1.25F};
    auto const x = polygnition::lanes<float, xs.size()>::load(xs.data());

    auto const got = poly::evaluate(poly::horner, p, x);

    static_assert(std::same_as<
                  decltype(got),
                  polygnition::split_complex<
                      polygnition::lanes<double, xs.size()>> const>);
    for (auto i = std::size_t{}; i < xs.size(); ++i) {
      auto const expected = poly::evaluate(poly::horner, p, xs[i]);
      ut::expect(ut::approx(got.real[i], expected.real(), 1e-12));
      ut::expect(ut::approx(got.imag[i], expected.imag(), 1e-12));
    }
  };

  ut::test("dorn_lifts_real_lanes_for_complex_coefficients") = [] {
    auto const p = poly::polynomial_t<std::complex<double>, 4>{
        std::complex<double>{1.0, -0.25}, std::complex<double>{-2.0, 0.5},
        std::complex<double>{3.0, -0.75}, std::complex<double>{4.0, 0.125},
        std::complex<double>{-5.0, 1.5}};
    auto const xs = std::array{-1.0F, -0.25F, 0.5F, 1.25F};
    auto const x = polygnition::lanes<float, xs.size()>::load(xs.data());

    auto const got = poly::evaluate(poly::dorn<2>, p, x);

    static_assert(std::same_as<
                  decltype(got),
                  polygnition::split_complex<
                      polygnition::lanes<double, xs.size()>> const>);
    for (auto i = std::size_t{}; i < xs.size(); ++i) {
      auto const expected = poly::evaluate(poly::horner, p, xs[i]);
      ut::expect(ut::approx(got.real[i], expected.real(), 1e-12));
      ut::expect(ut::approx(got.imag[i], expected.imag(), 1e-12));
    }
  };

  ut::test("estrin_lifts_real_lanes_for_complex_coefficients") = [] {
    auto const p = poly::polynomial_t<std::complex<double>, 4>{
        std::complex<double>{1.0, -0.25}, std::complex<double>{-2.0, 0.5},
        std::complex<double>{3.0, -0.75}, std::complex<double>{4.0, 0.125},
        std::complex<double>{-5.0, 1.5}};
    auto const xs = std::array{-1.0F, -0.25F, 0.5F, 1.25F};
    auto const x = polygnition::lanes<float, xs.size()>::load(xs.data());

    auto const got = poly::evaluate(poly::estrin, p, x);

    static_assert(std::same_as<
                  decltype(got),
                  polygnition::split_complex<
                      polygnition::lanes<double, xs.size()>> const>);
    for (auto i = std::size_t{}; i < xs.size(); ++i) {
      auto const expected = poly::evaluate(poly::horner, p, xs[i]);
      ut::expect(ut::approx(got.real[i], expected.real(), 1e-12));
      ut::expect(ut::approx(got.imag[i], expected.imag(), 1e-12));
    }
  };

  ut::test("batch_automatic_knuth_complex_points") = [] {
    constexpr auto p = poly::literal<1.0, -2.0, 3.0, -4.0, 5.0>();
    auto const xs = std::array{std::complex<double>{1.0, 0.0},
                               std::complex<double>{0.5, -0.25},
                               std::complex<double>{-0.125, 0.75}};
    auto out = std::array<std::complex<double>, xs.size()>{};

    auto const produced = poly::evaluate(poly::automatic, p,
                                         poly::batch_input(xs),
                                         poly::batch_output(out));

    ut::expect(produced.size() == xs.size());
    for (auto i = std::size_t{}; i < xs.size(); ++i) {
      auto const expected = poly::evaluate(poly::knuth, p, xs[i]);
      ut::expect(ut::approx(out[i].real(), expected.real(), 1e-12));
      ut::expect(ut::approx(out[i].imag(), expected.imag(), 1e-12));
    }
  };

  ut::test("batch_knuth_split_complex_soa") = [] {
    constexpr auto p = poly::literal<1.0, -2.0, 3.0, -4.0, 5.0>();
    auto const real = std::array{1.0, 0.5, -0.125, 0.75, -0.5};
    auto const imag = std::array{0.0, -0.25, 0.75, 0.125, -0.875};
    auto out_real = std::array<double, real.size()>{};
    auto out_imag = std::array<double, real.size()>{};

    auto const produced = poly::evaluate(
        poly::knuth, p, poly::split_complex_input(real, imag),
        poly::split_complex_output(out_real, out_imag));

    ut::expect(produced.real.size() == real.size());
    ut::expect(produced.imag.size() == imag.size());
    for (auto i = std::size_t{}; i < real.size(); ++i) {
      auto const z = std::complex<double>{real[i], imag[i]};
      auto const expected = poly::evaluate(poly::knuth, p, z);
      ut::expect(ut::approx(out_real[i], expected.real(), 1e-12));
      ut::expect(ut::approx(out_imag[i], expected.imag(), 1e-12));
    }
  };

  ut::test("batch_horner_split_complex_soa") = [] {
    constexpr auto p = poly::literal<1.0, -2.0, 3.0, -4.0, 5.0>();
    auto const real = std::array{1.0, 0.5, -0.125, 0.75, -0.5};
    auto const imag = std::array{0.0, -0.25, 0.75, 0.125, -0.875};
    auto out_real = std::array<double, real.size()>{};
    auto out_imag = std::array<double, real.size()>{};

    auto const produced = poly::evaluate(
        poly::horner, p, poly::split_complex_input(real, imag),
        poly::split_complex_output(out_real, out_imag));

    ut::expect(produced.real.size() == real.size());
    ut::expect(produced.imag.size() == imag.size());
    for (auto i = std::size_t{}; i < real.size(); ++i) {
      auto const z = polygnition::split_complex<double>{real[i], imag[i]};
      auto const expected = poly::evaluate(poly::horner, p, z);
      ut::expect(ut::approx(out_real[i], expected.real, 1e-12));
      ut::expect(ut::approx(out_imag[i], expected.imag, 1e-12));
    }
  };

  ut::test("batch_automatic_split_complex_soa") = [] {
    constexpr auto p = poly::literal<1.0, -2.0, 3.0, -4.0, 5.0>();
    auto const real = std::array{1.0, 0.5, -0.125, 0.75, -0.5, 0.25, -0.75};
    auto const imag = std::array{0.0, -0.25, 0.75, 0.125, -0.875, 0.5, 0.375};
    auto out_real = std::array<double, real.size()>{};
    auto out_imag = std::array<double, real.size()>{};

    auto const produced = poly::evaluate(
        poly::automatic, p, poly::split_complex_input(real, imag),
        poly::split_complex_output(out_real, out_imag));

    ut::expect(produced.real.size() == real.size());
    ut::expect(produced.imag.size() == imag.size());
    for (auto i = std::size_t{}; i < real.size(); ++i) {
      auto const z = std::complex<double>{real[i], imag[i]};
      auto const expected = poly::evaluate(poly::knuth, p, z);
      ut::expect(ut::approx(out_real[i], expected.real(), 1e-12));
      ut::expect(ut::approx(out_imag[i], expected.imag(), 1e-12));
    }
  };

  ut::test("split_complex_descriptors_match_raw_spans") = [] {
    constexpr auto p = poly::literal<1.0, -2.0, 3.0, -4.0, 5.0>();
    auto const real = std::array{1.0, 0.5, -0.125, 0.75, -0.5, 0.25, -0.75};
    auto const imag = std::array{0.0, -0.25, 0.75, 0.125, -0.875, 0.5, 0.375};
    auto descriptor_real = std::array<double, real.size()>{};
    auto descriptor_imag = std::array<double, real.size()>{};
    auto span_real = std::array<double, real.size()>{};
    auto span_imag = std::array<double, real.size()>{};

    auto const descriptor_result = poly::evaluate(
        poly::automatic, p, poly::split_complex_input(real, imag),
        poly::split_complex_output(descriptor_real, descriptor_imag));
    auto const span_result = poly::evaluate(
        poly::automatic, p, std::span<double const>{real},
        std::span<double const>{imag}, std::span<double>{span_real},
        std::span<double>{span_imag});

    auto const empty = poly::evaluate(
        poly::automatic, p, std::span<double const>{}, std::span<double const>{},
        std::span<double>{}, std::span<double>{});
    ut::expect(empty.real.empty() && empty.imag.empty());
    ut::expect(descriptor_result.real.size() == real.size());
    ut::expect(descriptor_result.imag.size() == imag.size());
    ut::expect(span_result.real.size() == real.size());
    ut::expect(span_result.imag.size() == imag.size());
    for (auto i = std::size_t{}; i < real.size(); ++i) {
      ut::expect(ut::approx(descriptor_real[i], span_real[i], 1e-12));
      ut::expect(ut::approx(descriptor_imag[i], span_imag[i], 1e-12));
    }
  };

  ut::test("batch_horner_split_complex_aos") = [] {
    using z_t = polygnition::split_complex<double>;
    constexpr auto p = poly::literal<1.0, -2.0, 3.0, -4.0, 5.0>();
    auto const xs =
        std::array{z_t{1.0, 0.0}, z_t{0.5, -0.25}, z_t{-0.125, 0.75},
                   z_t{0.75, 0.125}, z_t{-0.5, -0.875}};
    auto out = std::array<z_t, xs.size()>{};

    auto const produced = poly::evaluate(poly::horner, p,
                                         poly::batch_input(xs),
                                         poly::batch_output(out));

    ut::expect(produced.size() == xs.size());
    for (auto i = std::size_t{}; i < xs.size(); ++i) {
      auto const expected = poly::evaluate(poly::horner, p, xs[i]);
      ut::expect(ut::approx(out[i].real, expected.real, 1e-12));
      ut::expect(ut::approx(out[i].imag, expected.imag, 1e-12));
    }
  };

  ut::test("batch_automatic_split_complex_scalar_fallback_promotes_result") = [] {
    constexpr auto p = poly::literal<1.0, -100000000.0, 100000000.0, 0.0, 0.0>();
    auto const real = std::array{1.0F, 0.5F, -0.125F, 0.75F};
    auto const imag = std::array{0.0F, -0.25F, 0.75F, 0.125F};
    auto out_real = std::array<float, real.size()>{};
    auto out_imag = std::array<float, real.size()>{};

    auto const produced = poly::evaluate(
        poly::automatic, p, poly::split_complex_input(real, imag),
        poly::split_complex_output(out_real, out_imag));

    ut::expect(produced.real.size() == real.size());
    ut::expect(produced.imag.size() == imag.size());
    for (auto i = std::size_t{}; i < real.size(); ++i) {
      auto const expected = poly::evaluate(
          poly::horner, p, polygnition::split_complex<float>{real[i], imag[i]});
      ut::expect(ut::approx(out_real[i], static_cast<float>(expected.real),
                            1e-5F));
      ut::expect(ut::approx(out_imag[i], static_cast<float>(expected.imag),
                            1e-5F));
    }
  };

  ut::test("split_complex_batch_size_mismatch_is_an_error") = [] {
    constexpr auto p = poly::literal<1.0, -2.0, 3.0, -4.0, 5.0>();
    auto const real = std::array{1.0, 0.5, -0.125};
    auto const short_imag = std::array{0.0, -0.25};
    auto const imag = std::array{0.0, -0.25, 0.75};
    auto out_real = std::array<double, real.size()>{};
    auto out_imag = std::array<double, real.size()>{};
    auto short_out = std::array<double, short_imag.size()>{};
    auto input_threw = false;
    auto output_threw = false;

    try {
      (void)poly::evaluate(
          poly::knuth, p, poly::split_complex_input(real, short_imag),
          poly::split_complex_output(out_real, out_imag));
    } catch (std::invalid_argument const &) {
      input_threw = true;
    }
    try {
      (void)poly::evaluate(poly::automatic, p, std::span<double const>{real},
                           std::span<double const>{imag},
                           std::span<double>{out_real},
                           std::span<double>{short_out});
    } catch (std::invalid_argument const &) {
      output_threw = true;
    }

    ut::expect(input_threw);
    ut::expect(output_threw);
  };

  ut::test("batch_preprocessed_motzkin_and_user_strategy") = [] {
    auto const p = poly::polynomial_t{2.0, -5.0, 7.0, -11.0, 13.0};
    auto const pre = poly::preprocess_motzkin(p);
    auto const xs = std::array{-1.0, -0.25, 0.0, 0.5, 1.25};
    auto motzkin_out = std::array<double, xs.size()>{};
    auto sentinel_out = std::array<double, xs.size()>{};

    (void)poly::evaluate(poly::motzkin, pre, poly::batch_input(xs),
                         poly::batch_output(motzkin_out));
    (void)poly::evaluate(polygnition::test::sentinel_algorithm{}, p,
                         poly::batch_input(xs),
                         poly::batch_output(sentinel_out));

    for (auto i = std::size_t{}; i < xs.size(); ++i) {
      ut::expect(ut::approx(motzkin_out[i], poly::evaluate(poly::horner, p, xs[i]),
                            1e-12));
      ut::expect(ut::approx(sentinel_out[i],
                            poly::evaluate(poly::horner, p, xs[i]) + 1.0,
                            1e-12));
    }
  };

  ut::test("batch_hoists_scheme_prepare_once") = [] {
    constexpr auto p = poly::literal<1.0, -2.0, 3.0>();
    auto const xs = std::array{-1.0, -0.5, 0.25, 1.5, 2.0};
    auto out = std::array<double, xs.size()>{};

    polygnition::test::prepare_count = 0;
    (void)poly::evaluate(polygnition::test::counting_prepare_algorithm{}, p,
                         poly::batch_input(xs), poly::batch_output(out));

    ut::expect(polygnition::test::prepare_count == 1);
    for (auto i = std::size_t{}; i < xs.size(); ++i) {
      ut::expect(ut::approx(out[i], poly::evaluate(poly::horner, p, xs[i]),
                            1e-12));
    }
  };

  ut::test("batch_scalar_fallback_accepts_scalar_only_strategy") = [] {
    constexpr auto p = poly::literal<1.0, -2.0, 3.0>();
    auto const xs = std::array{-1.0, -0.5, 0.25, 1.5, 2.0};
    auto out = std::array<double, xs.size()>{};

    auto const produced = poly::evaluate(
        polygnition::test::scalar_only_algorithm{}, p, poly::batch_input(xs),
        poly::batch_output(out));

    ut::expect(produced.size() == xs.size());
    for (auto i = std::size_t{}; i < xs.size(); ++i) {
      ut::expect(ut::approx(out[i], poly::evaluate(poly::horner, p, xs[i]) + 2.0,
                            1e-12));
    }
  };

  ut::test("batch_size_mismatch_is_an_error") = [] {
    constexpr auto p = poly::literal<1.0, -2.0, 3.0>();
    auto const xs = std::array{0.0, 1.0, 2.0};
    auto out = std::array<double, 2>{};
    auto threw = false;
    try {
      (void)poly::evaluate(poly::horner, p, std::span<double const>{xs},
                           std::span<double>{out});
    } catch (std::invalid_argument const &) {
      threw = true;
    }
    ut::expect(threw);
  };

  ut::test("batch_descriptors_and_size_precondition") = [] {
    constexpr auto p = poly::literal<1.0, 2.0, 3.0, 4.0, 5.0>();
    auto const xs = std::array{0.0, 0.5, 1.0, 1.5};
    auto out = std::array<double, xs.size()>{};

    auto const produced = poly::evaluate(poly::motzkin, p,
                                         poly::batch_input(xs),
                                         poly::batch_output(out));
    ut::expect(produced.size() == xs.size());
    for (auto i = std::size_t{}; i < xs.size(); ++i) {
      ut::expect(ut::approx(out[i], poly::evaluate(poly::horner, p, xs[i]),
                            1e-12));
    }

    auto too_small = std::array<double, 3>{};
    auto threw = false;
    try {
      (void)poly::evaluate(poly::motzkin, p, poly::batch_input(xs),
                           poly::batch_output(too_small));
    } catch (std::invalid_argument const &) {
      threw = true;
    }
    ut::expect(threw);
  };

  ut::test("static split coefficients can select without equality") = [] {
    using split = polygnition::split_complex<double>;
    constexpr poly::polynomial_t<split, 1> p{split{2,3}, split{4,5}};
    constexpr auto value = poly::evaluate(poly::automatic, poly::static_poly<p>{}, 2.);
    static_assert(value.real == 8 && value.imag == 11);
  };

}
