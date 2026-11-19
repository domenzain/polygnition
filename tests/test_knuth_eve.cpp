#include <boost/ut.hpp>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <polygnition/knuth_eve.hpp>
#include <polygnition/poly.hpp>
#include <stdexcept>

namespace poly = polygnition::polynomial;
namespace ut = boost::ut;

namespace {
template <typename Preprocessed, typename X>
concept can_call_preprocessed =
    poly::automatically_evaluatable<Preprocessed, X>;

template <typename Preprocessed, typename X>
concept can_tuned_evaluate_preprocessed =
    poly::evaluatable<decltype(poly::automatic), Preprocessed, X>;

template <typename Preprocessed, typename X,
          polygnition::target::profile Profile>
concept can_call_preprocessed_with_profile = requires(Preprocessed pre, X x) {
  pre.template operator()<Profile>(x);
};

template <typename Preprocessed, typename X>
concept can_bound_preprocessed = requires(Preprocessed pre, X xmax) {
  poly::error_bound(poly::knuth_eve, pre, xmax);
};

template <typename P, typename Shift>
concept can_extract_shifted_odd_part = requires(P p, Shift shift) {
  poly::knuth_eve_odd_part(p, shift);
};

template <typename P>
concept can_extract_odd_part = requires(P p) {
  poly::knuth_eve_odd_part(p);
};

template <typename P, typename Shift, typename Alpha>
concept can_preprocess_shifted = requires(P p, Shift shift, Alpha alpha) {
  poly::preprocess_knuth_eve(p, shift, alpha);
};

template <typename P, typename Alpha>
concept can_preprocess = requires(P p, Alpha alpha) {
  poly::preprocess_knuth_eve(p, alpha);
};

[[nodiscard]] auto long_double_horner(auto const &p, long double x)
    -> long double {
  auto accum = 0.0L;
  for (auto const coeff : p) {
    accum = (accum * x) + static_cast<long double>(coeff);
  }
  return accum;
}

constexpr auto line = poly::literal<1.0, 0.0>();
constexpr auto prepared_line =
    poly::preprocess_knuth_eve(line, std::array<double, 0>{});
static_assert(prepared_line(1e200) == 1e200);

struct unsupported_preprocessed_argument {};
struct incompatible_scalar {};

using knuth_eve_preprocessed_subject = poly::knuth_eve_preprocessed_t<double, 5>;
static_assert(poly::detail::polynomial_subject<knuth_eve_preprocessed_subject>);
static_assert(poly::detail::selectable_univariate_subject<
              knuth_eve_preprocessed_subject>);
static_assert(!poly::detail::coefficient_polynomial_subject<
              knuth_eve_preprocessed_subject>);
static_assert(!poly::detail::graded_polynomial_operand<
              knuth_eve_preprocessed_subject>);
static_assert(poly::detail::selection_subject_traits<
                  knuth_eve_preprocessed_subject>::degree == 5);
static_assert(
    can_call_preprocessed<poly::knuth_eve_preprocessed_t<double, 5>, double>);
static_assert(can_call_preprocessed<poly::knuth_eve_preprocessed_t<double, 5>,
                                    polygnition::lanes<double, 4>>);
static_assert(can_call_preprocessed_with_profile<
              poly::knuth_eve_preprocessed_t<double, 5>, double,
              polygnition::target::profile::generic>);
static_assert(!can_call_preprocessed<
              poly::knuth_eve_preprocessed_t<double, 5>,
              unsupported_preprocessed_argument>);
static_assert(
    can_bound_preprocessed<poly::knuth_eve_preprocessed_t<double, 5>, double>);
static_assert(!can_bound_preprocessed<
              poly::knuth_eve_preprocessed_t<double, 5>,
              unsupported_preprocessed_argument>);

using runtime_quintic = poly::polynomial_t<double, 5>;
using runtime_integral_quintic = poly::polynomial_t<int, 5>;
using static_quintic =
    decltype(poly::literal<2.0, 3.0, 4.0, -7.0, -70.0, -29.0>());
static_assert(can_extract_odd_part<runtime_quintic>);
static_assert(can_extract_odd_part<static_quintic>);
static_assert(!can_extract_odd_part<runtime_integral_quintic>);
static_assert(can_extract_shifted_odd_part<runtime_integral_quintic, double>);
static_assert(can_extract_shifted_odd_part<static_quintic, float>);
static_assert(
    !can_extract_shifted_odd_part<runtime_quintic, incompatible_scalar>);
static_assert(can_preprocess<runtime_quintic, std::array<double, 2>>);
static_assert(can_preprocess<runtime_integral_quintic, std::array<double, 2>>);
static_assert(can_preprocess<static_quintic, std::array<float, 2>>);
static_assert(can_preprocess_shifted<runtime_quintic, float,
                                     std::array<double, 2>>);
static_assert(!can_preprocess<runtime_quintic, std::array<double, 1>>);
static_assert(
    !can_preprocess<runtime_quintic, std::array<incompatible_scalar, 2>>);
static_assert(!can_preprocess_shifted<runtime_quintic, incompatible_scalar,
                                      std::array<double, 2>>);
static_assert(poly::detail::knuth_eve_quadratic_count_v<0> == 0);
static_assert(std::same_as<
              decltype(poly::detail::strategy_constant<
                       poly::detail::strategy_category::knuth_eve, 0>()),
              poly::algorithm::knuth_eve_t>);
static_assert(std::same_as<
              poly::selected_algorithm_t<
                  poly::knuth_eve_preprocessed_t<double, 5>, double>,
              poly::algorithm::knuth_eve_t>);
static_assert(std::same_as<
              poly::selected_algorithm_t<
                  poly::knuth_eve_preprocessed_t<double, 5>, int>,
              poly::algorithm::knuth_eve_t>);
static_assert(std::same_as<
              poly::selected_algorithm_t<
                  poly::knuth_eve_preprocessed_t<double, 5>,
                  std::complex<double>>,
              poly::algorithm::knuth_eve_t>);
static_assert(can_tuned_evaluate_preprocessed<
              poly::knuth_eve_preprocessed_t<double, 5>, int>);
static_assert(can_tuned_evaluate_preprocessed<
              poly::knuth_eve_preprocessed_t<double, 5>,
              std::complex<double>>);
static_assert(!can_tuned_evaluate_preprocessed<
              poly::knuth_eve_preprocessed_t<double, 5>,
              unsupported_preprocessed_argument>);
static_assert(std::same_as<
              typename poly::selected_batch_t<
                  poly::knuth_eve_preprocessed_t<double, 5>, double>::algorithm_type,
              poly::algorithm::knuth_eve_t>);
} // namespace

int main() {
  ut::test("knuth_eve_odd_part_extracts_roots_polynomial") = [] {
    // p(x)=((2x+3)(x²+7)-13)(x²-5)+11
    // odd part: 2s²+4s-70 = 2(s-5)(s+7)
    constexpr auto p = poly::literal<2.0, 3.0, 4.0, -7.0, -70.0, -29.0>();
    constexpr auto odd = poly::knuth_eve_odd_part(p);

    static_assert(odd == poly::literal<2.0, 4.0, -70.0>());
  };

  ut::test("knuth_eve_preprocessed_degree5_matches_horner") = [] {
    constexpr auto p = poly::literal<2.0, 3.0, 4.0, -7.0, -70.0, -29.0>();
    constexpr auto pre = poly::preprocess_knuth_eve(p, std::array{5.0, -7.0});

    static_assert(pre.base == poly::polynomial_t{2.0, 3.0});
    static_assert(pre.alpha == std::array{5.0, -7.0});
    static_assert(pre.gamma == std::array{11.0, -13.0});
    static_assert(pre(0.25) == poly::evaluate(poly::horner, p, 0.25));
    static_assert(poly::evaluate(poly::automatic, pre, 0.25) == pre(0.25));

    for (auto const x : std::array{-2.0, -0.5, 0.0, 0.75, 3.0}) {
      auto const got = pre(x);
      auto const expected = poly::evaluate(poly::horner, p, x);
      ut::expect(ut::approx(got, expected, 1e-10));
    }
  };

  ut::test("successive_reductions_retain_quotient_and_remainders") = [] {
    constexpr auto p =
        poly::literal<2., 3., -20., -25., 70., 82., -100., -118., 48., 67.>();
    constexpr auto pre = poly::preprocess_knuth_eve(p, std::array{1., 2., 3., 4.});
    static_assert(pre.base == poly::polynomial_t{2., 3.});
    static_assert(pre.gamma == std::array{9., -2., 7., 5.});
  };

  ut::test("knuth_eve_preprocessing_rejects_non_roots") = [] {
    auto const p = poly::polynomial_t{2.0, 3.0, 4.0, -7.0, -70.0, -29.0};
    auto rejected = false;

    try {
      (void)poly::preprocess_knuth_eve(p, std::array{0.0, -7.0});
    } catch (std::invalid_argument const &) {
      rejected = true;
    }

    ut::expect(rejected);
  };

  ut::test("knuth_eve_preprocessing_policy_can_be_unchecked") = [] {
    auto const p = poly::polynomial_t{2.0, 3.0, 4.0, -7.0, -70.0, -29.0};
    auto const pre = poly::preprocess_knuth_eve(
        p, std::array{0.0, -7.0},
        poly::unchecked_knuth_eve_remainder_policy{});

    ut::expect(pre.alpha == std::array{0.0, -7.0});
  };

  ut::test("knuth_eve_remainder_policy_rejects_nonfinite_residuals") = [] {
    auto rejected_nan = false;
    try {
      poly::default_knuth_eve_remainder_policy{}(
          std::numeric_limits<double>::quiet_NaN(), 1.0, 3);
    } catch (std::invalid_argument const &) {
      rejected_nan = true;
    }
    ut::expect(rejected_nan);

    auto rejected_inf_scale = false;
    try {
      poly::default_knuth_eve_remainder_policy{}(
          0.0, std::numeric_limits<double>::infinity(), 3);
    } catch (std::invalid_argument const &) {
      rejected_inf_scale = true;
    }
    ut::expect(rejected_inf_scale);
  };

  ut::test("knuth_eve_error_bound_covers_long_double_oracle") = [] {
    constexpr auto p = poly::literal<2.0, 3.0, 4.0, -7.0, -70.0, -29.0>();
    constexpr auto pre = poly::preprocess_knuth_eve(p, std::array{5.0, -7.0});
    constexpr auto bound = poly::error_bound(poly::knuth_eve, pre, 1.0);
    static_assert(bound > 0.0);

    auto const x = 0.75;
    auto const got = poly::evaluate(poly::knuth_eve, pre, x);
    auto const oracle = long_double_horner(p, x);

    ut::expect(std::abs(static_cast<long double>(got) - oracle) <= bound);
  };

  ut::test("knuth_eve_preprocessed_degree5_batch_matches_horner") = [] {
    constexpr auto p = poly::literal<2.0, 3.0, 4.0, -7.0, -70.0, -29.0>();
    constexpr auto pre = poly::preprocess_knuth_eve(p, std::array{5.0, -7.0});

    std::array xs{-2.0, -1.25, -0.5, 0.0, 0.25, 0.75, 1.5, 2.25, 3.0};
    std::array<double, xs.size()> out{};

    (void)poly::evaluate(poly::knuth_eve, pre, poly::batch_input(xs),
                         poly::batch_output(out));

    for (auto i = std::size_t{}; i < xs.size(); ++i) {
      auto const expected = poly::evaluate(poly::horner, p, xs[i]);
      ut::expect(ut::approx(out[i], expected, 1e-10));
    }
  };

  ut::test("knuth_eve_preprocessed_even_degree_keeps_quadratic_base") = [] {
    // p(x)=((4x²-2x+1)(x²+5)-11)(x²-3)+7
    constexpr auto p =
        poly::literal<4.0, -2.0, 9.0, -4.0, -69.0, 30.0, 25.0>();
    constexpr auto pre = poly::preprocess_knuth_eve(p, std::array{3.0, -5.0});

    static_assert(pre.base == poly::polynomial_t{4.0, -2.0, 1.0});
    static_assert(pre.gamma == std::array{7.0, -11.0});

    for (auto const x : std::array{-1.5, -0.25, 0.0, 0.5, 2.0}) {
      auto const got = pre(x);
      auto const expected = poly::evaluate(poly::horner, p, x);
      ut::expect(ut::approx(got, expected, 1e-9));
    }
  };

  ut::test("knuth_eve_preprocessed_shifted_polynomial_matches_horner") = [] {
    // p(x) = F(x-1.5), where
    // F(u)=((2u+3)(u²+7)-13)(u²-5)+11.
    constexpr auto p =
        poly::literal<2.0, -12.0, 31.0, -52.0, -11.875, 46.75>();
    constexpr auto pre =
        poly::preprocess_knuth_eve(p, 1.5, std::array{5.0, -7.0});

    static_assert(pre.shift == 1.5);
    static_assert(pre.base == poly::polynomial_t{2.0, 3.0});
    static_assert(pre.gamma == std::array{11.0, -13.0});

    for (auto const x : std::array{-1.0, 0.0, 1.5, 2.25, 4.0}) {
      auto const got = pre(x);
      auto const expected = poly::evaluate(poly::horner, p, x);
      ut::expect(ut::approx(got, expected, 1e-9));
    }
  };
}
