#include <array>
#include <boost/ut.hpp>
#include <climits>
#include <cmath>
#include <complex>
#include <cstdint>
#include <iterator>
#include <limits>
#include <numeric>
#include <polygnition/dev/helpers.hpp>
#include <polygnition/poly.hpp>
#include <polygnition/taylor.hpp>
#include <ranges>
#include <type_traits>
#include <utility>

namespace poly = polygnition::polynomial;
namespace target = polygnition::target;
namespace dev = polygnition::dev;
namespace ut = boost::ut;

namespace {
constexpr auto coffee_lake = poly::tuned<target::profile::x86_intel_coffee_lake>;
static_assert(poly::evaluate(coffee_lake, poly::polynomial_t{0x1p-900, 0., 0., 0.},
                             0x1p600) == 0x1p900);
static_assert([] {
  constexpr double m = std::numeric_limits<double>::max();
  return poly::evaluate(coffee_lake, poly::polynomial_t{-m, 0., m, m}, 1.) == m;
}());
static_assert([] {
  poly::polynomial_t<double, 80> p{};
  p.back() = 1.;
  std::array x{0., 0x1p140, 1.}, y{0., 0., 0.};
  (void)poly::evaluate(poly::tuned<target::profile::x86_amd_zen3>, p,
                       poly::batch_input(x), poly::batch_output(y));
  return y == std::array{1., 1., 1.};
}());

template <int N, std::size_t... I>
[[nodiscard]] consteval auto static_floating_poly_impl(std::index_sequence<I...>) {
  return poly::literal<static_cast<double>(I + 1)...>();
}

template <int N> [[nodiscard]] consteval auto static_floating_poly() {
  return static_floating_poly_impl<N>(std::make_index_sequence<static_cast<std::size_t>(N + 1)>{});
}

template <typename P, typename V, typename Expected>
inline constexpr bool selects = std::is_same_v<poly::selected_algorithm_t<P, V>, Expected>;

template <target::profile Profile, typename P, typename V, typename Expected>
inline constexpr bool selects_for =
    std::is_same_v<poly::selected_algorithm_t_for<Profile, P, V>,
                   Expected>;

template <typename Selection>
concept exposes_unroll = requires { Selection::unroll; };

template <poly::detail::evaluation_intent Intent, typename P, typename V>
concept selectable_for_generic_intent = requires {
  poly::detail::select_algorithm_for<target::profile::generic, Intent, P, V>();
};

template <int N>
using floating_t = poly::polynomial_t<double, N>;
template <int N>
using complex_t = poly::polynomial_t<std::complex<double>, N>;


// A scalar point uses the latency bands. Four independent points use the
// throughput bands even though both arguments contain the same scalar type.
static_assert(selects_for<target::profile::generic, floating_t<12>, double, poly::algorithm::horner_t>);
static_assert(selects_for<target::profile::generic, floating_t<12>, polygnition::lanes<double, 4>,
                      poly::algorithm::dorn_t<4>>);
static_assert(selects_for<target::profile::generic, floating_t<20>, double, poly::algorithm::dorn_t<4>>);

template <target::profile SupportedProfile>
struct profile_only_coefficient {
  double value{};

  [[nodiscard]] friend constexpr auto tag_invoke(
      poly::evaluate_t, poly::algorithm::tuned_t<SupportedProfile>,
      profile_only_coefficient const &coefficient, double x) -> double {
    return coefficient.value + x;
  }
};

template <target::profile SupportedProfile>
using profile_only_outer_t =
    poly::polynomial_t<profile_only_coefficient<SupportedProfile>, 0>;

template <target::profile Profile, typename P, typename... Vars>
concept has_selected_algorithm_for = requires {
  typename poly::selected_algorithm_t_for<Profile, P, Vars...>;
};

struct fake_simd {
  using value_type = double;
  double value{};

  [[nodiscard]] static constexpr auto size() -> std::size_t { return 4; }

  constexpr fake_simd() = default;
  constexpr fake_simd(double v) : value{v} {}
};

[[nodiscard]] constexpr auto operator+(fake_simd a, fake_simd b) -> fake_simd { return {a.value + b.value}; }
[[nodiscard]] constexpr auto operator-(fake_simd a, fake_simd b) -> fake_simd { return {a.value - b.value}; }
[[nodiscard]] constexpr auto operator-(fake_simd a) -> fake_simd { return {-a.value}; }
[[nodiscard]] constexpr auto operator*(fake_simd a, fake_simd b) -> fake_simd { return {a.value * b.value}; }

struct fake_float_simd {
  using value_type = float;
  float value{};

  [[nodiscard]] static constexpr auto size() -> std::size_t { return 4; }

  constexpr fake_float_simd() = default;
  constexpr fake_float_simd(float v) : value{v} {}
};

[[nodiscard]] constexpr auto operator+(fake_float_simd a, fake_float_simd b) -> fake_float_simd { return {a.value + b.value}; }
[[nodiscard]] constexpr auto operator-(fake_float_simd a, fake_float_simd b) -> fake_float_simd { return {a.value - b.value}; }
[[nodiscard]] constexpr auto operator-(fake_float_simd a) -> fake_float_simd { return {-a.value}; }
[[nodiscard]] constexpr auto operator*(fake_float_simd a, fake_float_simd b) -> fake_float_simd { return {a.value * b.value}; }

static_assert(polygnition::simd_like<fake_simd>);
static_assert(polygnition::simd_like<fake_float_simd>);
using split_fake_simd = polygnition::split_complex<fake_simd>;
static_assert(std::is_same_v<poly::detail::eval_result_t<floating_t<12>,
                                                         split_fake_simd>,
                             split_fake_simd>);
static_assert(poly::detail::strategy_conforms<
              poly::detail::algorithm_choice{poly::detail::strategy_category::knuth, 0},
              floating_t<12>, split_fake_simd>());
static_assert(std::is_same_v<
              poly::detail::eval_result_t<poly::polynomial_t<long double, 12>,
                                          split_fake_simd>,
              split_fake_simd>);
static_assert(std::is_same_v<
              poly::detail::eval_result_t<poly::polynomial_t<double, 3>,
                                          fake_float_simd>,
              fake_float_simd>);
static_assert(poly::detail::horner_evaluable_at<
              poly::polynomial_t<double, 3>, fake_float_simd>);
using fake_simd_key = poly::detail::selection_key<
    floating_t<20>, fake_simd, poly::detail::evaluation_intent::throughput>;
using fake_simd_latency_key = poly::detail::selection_key<
    floating_t<20>, fake_simd, poly::detail::evaluation_intent::latency>;
using float_key = poly::detail::selection_key<
    poly::polynomial_t<float, 20>, float,
    poly::detail::evaluation_intent::latency>;
static_assert(fake_simd_key::coeff_bits == 64);
static_assert(fake_simd_key::var_bits == 64);
static_assert(fake_simd_key::lanes == 4);
static_assert(fake_simd_latency_key::intent ==
              poly::detail::evaluation_intent::latency);
static_assert(poly::detail::packed_selection_argument<fake_simd>);
static_assert(poly::detail::packed_selection_argument<split_fake_simd>);
static_assert(!poly::detail::packed_selection_argument<
              polygnition::split_complex<double>>);
static_assert(poly::detail::default_selection_intent_for<fake_simd>() ==
              poly::detail::evaluation_intent::throughput);
static_assert(poly::detail::default_selection_intent_for<split_fake_simd>() ==
              poly::detail::evaluation_intent::throughput);
static_assert(selectable_for_generic_intent<
              poly::detail::evaluation_intent::latency, floating_t<20>,
              fake_simd>);
static_assert(selectable_for_generic_intent<
              poly::detail::evaluation_intent::latency, floating_t<20>,
              split_fake_simd>);
static_assert(std::is_same_v<
              decltype(poly::detail::select_algorithm_for<
                  target::profile::generic,
                  poly::detail::evaluation_intent::latency, floating_t<20>,
                  fake_simd>()),
              poly::algorithm::dorn_t<4>>);
static_assert(std::is_same_v<
              decltype(poly::detail::select_algorithm_for<
                  target::profile::generic,
                  poly::detail::evaluation_intent::latency, floating_t<20>,
                  split_fake_simd>()),
              poly::algorithm::knuth_t>);
static_assert(std::is_same_v<
              poly::selected_algorithm_t_for<target::profile::generic,
                                             floating_t<20>, fake_simd>,
              decltype(poly::detail::select_algorithm_for<
                  target::profile::generic,
                  poly::detail::evaluation_intent::throughput, floating_t<20>,
                  fake_simd>())>);
static_assert(std::is_same_v<
              poly::selected_algorithm_t_for<target::profile::generic,
                                             floating_t<20>, split_fake_simd>,
              decltype(poly::detail::select_algorithm_for<
                  target::profile::generic,
                  poly::detail::evaluation_intent::throughput, floating_t<20>,
                  split_fake_simd>())>);
static_assert(float_key::coeff_bits == 32);
static_assert(float_key::var_bits == 32);
static_assert(poly::detail::executable_algorithm<poly::algorithm::horner_t>);
static_assert(poly::detail::algorithm_selector<poly::algorithm::tuned_t<
              target::profile::generic>>);
static_assert(!poly::detail::executable_algorithm<poly::algorithm::tuned_t<
              target::profile::generic>>);
using multivariate_inner_t = floating_t<14>;
using multivariate_outer_t = poly::polynomial_t<multivariate_inner_t, 0>;
using generic_multivariate_plan = poly::selected_algorithm_t_for<
    target::profile::generic, multivariate_outer_t, double, double>;
using zen3_multivariate_plan = poly::selected_algorithm_t_for<
    target::profile::x86_amd_zen3, multivariate_outer_t, double, double>;
static_assert(std::same_as<
              generic_multivariate_plan,
              poly::algorithm::tuned_t<target::profile::generic>>);
static_assert(std::same_as<
              zen3_multivariate_plan,
              poly::algorithm::tuned_t<target::profile::x86_amd_zen3>>);
static_assert(std::same_as<
              poly::selected_algorithm_t_for<target::profile::generic,
                                             multivariate_inner_t, double>,
              poly::algorithm::horner_t>);
static_assert(std::same_as<
              poly::selected_algorithm_t_for<target::profile::x86_amd_zen3,
                                             multivariate_inner_t, double>,
              poly::algorithm::dorn_t<4>>);
using zen3_only_outer =
    profile_only_outer_t<target::profile::x86_amd_zen3>;
using generic_only_outer = profile_only_outer_t<target::profile::generic>;
static_assert(has_selected_algorithm_for<target::profile::x86_amd_zen3,
                                         zen3_only_outer, double, double>);
static_assert(!has_selected_algorithm_for<target::profile::generic,
                                          zen3_only_outer, double, double>);
static_assert(has_selected_algorithm_for<target::profile::generic,
                                         generic_only_outer, double, double>);
static_assert(!has_selected_algorithm_for<target::profile::x86_amd_zen3,
                                          generic_only_outer, double, double>);
static_assert(poly::evaluatable<
              poly::algorithm::tuned_t<target::profile::x86_amd_zen3>,
              zen3_only_outer, double, double>);
static_assert(!poly::evaluatable<
              poly::algorithm::tuned_t<target::profile::generic>,
              zen3_only_outer, double, double>);
static_assert(poly::evaluatable<poly::algorithm::multivariate_horner_t,
                               zen3_only_outer, double, double> ==
              (target::configured == target::profile::x86_amd_zen3));
constexpr auto zen3_only_polynomial =
    zen3_only_outer{profile_only_coefficient<
        target::profile::x86_amd_zen3>{4.0}};
static_assert(poly::evaluate(
                  poly::tuned<target::profile::x86_amd_zen3>,
                  zen3_only_polynomial, 2.0, 3.0) == 7.0);
using float_batch_selection = poly::selected_batch_t_for<
    target::profile::generic, poly::polynomial_t<float, 20>, float>;
static_assert(std::is_same_v<typename float_batch_selection::algorithm_type,
                             poly::algorithm::dorn_t<4>>);
static_assert(float_batch_selection::lanes ==
              poly::detail::clamp_batch_lane_count<float>(8));
static_assert(exposes_unroll<float_batch_selection>);
static_assert(float_batch_selection::unroll ==
              poly::detail::selected_batch_t_for<
                  target::profile::generic, poly::polynomial_t<float, 20>,
                  float>::unroll);
static_assert(float_batch_selection::target_profile ==
              target::profile::generic);
static_assert(std::same_as<typename float_batch_selection::argument_type,
                           float>);

using safe_quartic_t = decltype(poly::literal<1.0, 2.0, 3.0, 4.0, 5.0>());
static_assert(poly::detail::polynomial_subject<safe_quartic_t>);
static_assert(poly::detail::coefficient_polynomial_subject<safe_quartic_t>);
static_assert(poly::detail::selectable_univariate_subject<safe_quartic_t>);
static_assert(poly::detail::graded_polynomial_operand<safe_quartic_t>);
static_assert(poly::detail::polynomial_subject_traits_t<safe_quartic_t>::kind ==
              poly::detail::subject_kind::ring_polynomial);
static_assert(std::same_as<typename poly::detail::polynomial_subject_traits_t<
                              safe_quartic_t>::grading,
                           poly::detail::extend_grading>);
static_assert(
    poly::detail::motzkin_polynomial_is_preprocessable_v<safe_quartic_t>);
static_assert(poly::detail::motzkin_polynomial_is_safe<safe_quartic_t>());

// A widened conditioning estimate must not hide overflow while preparing the
// actual coefficient type, nor make the automatic call ill-formed itself.
constexpr auto subnormal_quartic =
    poly::literal<1.621e-43f, -9.271e-43f, 2.6731e-42f, -4.1442e-42f,
                  1.0e-40f>();
static_assert(
    !selects<decltype(subnormal_quartic), float, poly::algorithm::motzkin_t>);
static_assert(subnormal_quartic(0.0f) == subnormal_quartic.coeff<0>());

template <std::floating_point T>
consteval auto overflowing_quartic_preparation_falls_back() -> bool {
  constexpr auto p =
      poly::literal<std::numeric_limits<T>::min(),
                    std::numeric_limits<T>::max() / T{2}, T{3}, T{4}, T{5}>();
  return !selects<decltype(p), T, poly::algorithm::motzkin_t> && p(T{}) == T{5};
}
static_assert(overflowing_quartic_preparation_falls_back<float>());
static_assert(overflowing_quartic_preparation_falls_back<double>());
static_assert(overflowing_quartic_preparation_falls_back<long double>());

constexpr auto safe_quartic_beta =
    poly::detail::motzkin_beta_chain(1.0, 2.0, 3.0, 4.0, 5.0);
constexpr auto safe_quartic_preprocessed =
    poly::preprocess_motzkin(safe_quartic_t{});
static_assert(safe_quartic_preprocessed.beta0 == safe_quartic_beta.beta0);
static_assert(safe_quartic_preprocessed.beta1 == safe_quartic_beta.beta1);
static_assert(safe_quartic_preprocessed.beta2 == safe_quartic_beta.beta2);
static_assert(safe_quartic_preprocessed.beta3 == safe_quartic_beta.beta3);
static_assert(poly::detail::polynomial_subject<
              decltype(safe_quartic_preprocessed)>);
static_assert(poly::detail::selectable_univariate_subject<
              decltype(safe_quartic_preprocessed)>);
static_assert(!poly::detail::coefficient_polynomial_subject<
              decltype(safe_quartic_preprocessed)>);
static_assert(!poly::detail::graded_polynomial_operand<
              decltype(safe_quartic_preprocessed)>);
static_assert(poly::detail::polynomial_subject_traits_t<
                  decltype(safe_quartic_preprocessed)>::kind ==
              poly::detail::subject_kind::preprocessed_evaluatable);
static_assert(std::is_same_v<
              poly::selected_algorithm_t<decltype(safe_quartic_preprocessed), double>,
              poly::algorithm::motzkin_t>);
using safe_quartic_key = poly::detail::selection_key<
    safe_quartic_t, double, poly::detail::evaluation_intent::latency>;
constexpr auto safe_quartic_choice =
    poly::detail::profile_tuning<target::profile::generic>::table::
        template try_select_valid_choice<safe_quartic_key, safe_quartic_t,
                                         double>();
static_assert(safe_quartic_choice.has_value());
static_assert(safe_quartic_choice->strategy ==
              poly::detail::strategy_category::motzkin);
using safe_quartic_batch_selection =
    poly::selected_batch_t_for<target::profile::generic, safe_quartic_t, double>;
static_assert(std::is_same_v<typename safe_quartic_batch_selection::algorithm_type,
                             poly::algorithm::motzkin_t>);
static_assert(safe_quartic_batch_selection::lanes ==
              poly::detail::clamp_batch_lane_count<double>(4));

using zero_static_t = decltype(poly::literal<0.0, 0.0>());
static_assert(
    poly::detail::static_polynomial_effective_degree<zero_static_t::value>() ==
    -1);
static_assert(poly::detail::selection_subject_traits<zero_static_t>::degree ==
              -1);

using zero_leading_quartic_t =
    decltype(poly::literal<0.0, 1.0, 2.0, 3.0, 4.0>());
static_assert(!poly::detail::motzkin_polynomial_is_preprocessable_v<
              zero_leading_quartic_t>);
static_assert(!poly::detail::motzkin_polynomial_is_safe<zero_leading_quartic_t>());
using zero_leading_key = poly::detail::selection_key<
    zero_leading_quartic_t, double, poly::detail::evaluation_intent::latency>;
static_assert(zero_leading_key::degree == 3);
static_assert(zero_leading_key::shape ==
              poly::detail::coefficient_shape::any);
static_assert(selects<decltype(poly::literal<0.0, 1.0, 2.0, 3.0, 4.0>()),
                      double,
                      poly::selected_algorithm_t<floating_t<3>, double>>);
static_assert(selects<decltype(poly::literal<1.0, 2.0, 3.0, 4.0, 5.0>()),
                      double, poly::algorithm::motzkin_t>);
static_assert(selects<decltype(poly::literal<1.0, 3.0, 2.0, -100000000.0,
                                             -20000000000000000.0>()),
                      double,
                      poly::selected_algorithm_t<floating_t<4>, double>>);
static_assert(poly::detail::motzkin_polynomial_is_preprocessable_v<floating_t<4>>);
static_assert(!poly::detail::motzkin_polynomial_is_safe<floating_t<4>>());
static_assert(selects_for<target::profile::generic, floating_t<1>,
                          std::complex<double>, poly::algorithm::horner_t>);
static_assert(selects_for<target::profile::generic, floating_t<2>,
                          std::complex<double>, poly::algorithm::horner_t>);
static_assert(selects_for<target::profile::generic, floating_t<2>,
                          std::complex<float>, poly::algorithm::horner_t>);
static_assert(selects_for<target::profile::generic, floating_t<3>,
                          std::complex<double>, poly::algorithm::horner_t>);
static_assert(selects_for<target::profile::generic, floating_t<4>,
                          std::complex<double>, poly::algorithm::knuth_t>);
static_assert(selects_for<target::profile::generic,
                          poly::polynomial_t<std::int64_t, 3>,
                          std::complex<double>, poly::algorithm::horner_t>);
static_assert(std::is_same_v<
              poly::detail::eval_result_t<floating_t<2>, std::complex<float>>,
              std::complex<double>>);
static_assert(requires(floating_t<2> p, std::complex<float> z) {
  { p(z) } -> std::same_as<std::complex<double>>;
});
static_assert(selects_for<target::profile::generic,
                          poly::polynomial_t<std::int64_t, 4>,
                          std::complex<double>, poly::algorithm::knuth_t>);
static_assert(selects<decltype(poly::literal<1.0f, 2.0f, 3.0f, 4.0f, 5.0f>()),
                      float, poly::algorithm::motzkin_t>);
using taylor_key = poly::detail::selection_key<
    floating_t<7>, poly::dual<double>, poly::detail::evaluation_intent::latency>;
static_assert(taylor_key::var_kind == poly::detail::value_category::other);
static_assert(poly::detail::strategy_conforms<
              poly::detail::algorithm_choice{
                  poly::detail::strategy_category::horner, 0},
              floating_t<7>, poly::dual<double>>());
static_assert(selects<floating_t<7>, poly::dual<double>,
                      poly::algorithm::horner_t>);
static_assert(selects<decltype(poly::literal<1.0, 2.0, 3.0, 4.0, 5.0>()),
                      poly::dual<double>, poly::algorithm::horner_t>);

using complex_coeff_lane_result =
    poly::detail::eval_result_t<complex_t<2>, polygnition::lanes<float, 4>>;
static_assert(std::is_same_v<
              complex_coeff_lane_result,
              polygnition::split_complex<polygnition::lanes<double, 4>>>);
using split_coeff_lane_result =
    poly::detail::eval_result_t<poly::polynomial_t<complex_coeff_lane_result, 2>,
                                polygnition::lanes<float, 4>>;
static_assert(std::is_same_v<split_coeff_lane_result,
                             complex_coeff_lane_result>);
static_assert(poly::detail::strategy_conforms<
              poly::detail::algorithm_choice{poly::detail::strategy_category::horner, 0},
              complex_t<2>, polygnition::lanes<float, 4>>());
static_assert(poly::detail::strategy_conforms<
              poly::detail::algorithm_choice{poly::detail::strategy_category::estrin, 0},
              complex_t<4>, polygnition::lanes<float, 4>>());

using batch_real_selection =
    poly::selected_batch_t_for<target::profile::generic, floating_t<20>, double>;
using mixed_precision_real_batch_selection =
    poly::selected_batch_t_for<target::profile::generic, floating_t<20>, float>;
static_assert(std::is_same_v<
              typename mixed_precision_real_batch_selection::algorithm_type,
              typename batch_real_selection::algorithm_type>);
static_assert(mixed_precision_real_batch_selection::lanes ==
              batch_real_selection::lanes);
static_assert(mixed_precision_real_batch_selection::unroll ==
              batch_real_selection::unroll);

using split_complex_double = polygnition::split_complex<double>;
using split_complex_float = polygnition::split_complex<float>;
using split_complex_lanes4 =
    polygnition::split_complex<polygnition::lanes<double, 4>>;
using split_complex_float_lanes4 =
    polygnition::split_complex<polygnition::lanes<float, 4>>;
using split_complex_lanes4_shape = poly::detail::value_shape_t<split_complex_lanes4>;
static_assert(std::same_as<split_complex_lanes4_shape::scalar_type, double>);
static_assert(split_complex_lanes4_shape::lane_count == 4);
static_assert(split_complex_lanes4_shape::complex ==
              poly::detail::complex_structure::split_complex);
static_assert(std::same_as<
              poly::detail::compose_value_shape_t<
                  poly::detail::complex_structure::split_complex, float, 4>,
              split_complex_float_lanes4>);
static_assert(std::is_same_v<poly::detail::batch_argument_t<double, 4>,
                             polygnition::lanes<double, 4>>);
static_assert(std::is_same_v<
              poly::detail::eval_result_t<floating_t<12>,
                                          polygnition::lanes<float, 4>>,
              polygnition::lanes<double, 4>>);
static_assert(poly::detail::batch_strategy_conforms<
              poly::detail::algorithm_choice{poly::detail::strategy_category::horner, 0},
              floating_t<12>, float, 4>());
static_assert(std::is_same_v<
              poly::detail::batch_argument_t<split_complex_double, 4>,
              split_complex_lanes4>);
static_assert(std::is_same_v<
              poly::detail::batch_argument_t<split_complex_float, 4>,
              split_complex_float_lanes4>);
static_assert(std::is_same_v<
              poly::detail::batch_argument_t<std::complex<double>, 1>,
              std::complex<double>>);
static_assert(!poly::detail::lane_composable<std::complex<double>, 4>);
static_assert(!poly::detail::batch_argument_available<std::complex<double>, 4>);
using complex_aos_batch_selection = poly::selected_batch_t_for<
    target::profile::generic, floating_t<12>, std::complex<double>>;
static_assert(std::is_same_v<typename complex_aos_batch_selection::algorithm_type,
                             poly::algorithm::knuth_t>);
static_assert(complex_aos_batch_selection::lanes == 1);
using split_complex_batch_selection = poly::selected_batch_t_for<
    target::profile::generic, floating_t<12>, split_complex_double>;
static_assert(std::is_same_v<typename split_complex_batch_selection::algorithm_type,
                             poly::algorithm::knuth_t>);
static_assert(split_complex_batch_selection::lanes ==
              poly::detail::clamp_batch_lane_count<double>(4));
static_assert(std::is_same_v<
              poly::detail::eval_result_t<floating_t<12>, split_complex_double>,
              split_complex_double>);
static_assert(std::is_same_v<
              poly::detail::eval_result_t<floating_t<12>, split_complex_lanes4>,
              split_complex_lanes4>);
static_assert(std::is_same_v<
              poly::detail::eval_result_t<floating_t<12>,
                                          split_complex_float_lanes4>,
              split_complex_lanes4>);
static_assert(poly::detail::strategy_conforms<
              poly::detail::algorithm_choice{poly::detail::strategy_category::knuth, 0},
              floating_t<12>, split_complex_lanes4>());
static_assert(poly::detail::batch_strategy_conforms<
              poly::detail::algorithm_choice{poly::detail::strategy_category::knuth, 0},
              floating_t<12>, split_complex_double, 4>());
static_assert(poly::detail::batch_strategy_conforms<
              poly::detail::algorithm_choice{poly::detail::strategy_category::knuth, 0},
              floating_t<12>, split_complex_float, 4>());
static_assert(!poly::detail::batch_strategy_conforms<
              poly::detail::algorithm_choice{poly::detail::strategy_category::knuth, 0},
              floating_t<12>, std::complex<double>, 4>());

using split_linear_batch_selection = poly::selected_batch_t_for<
    target::profile::generic, floating_t<1>, split_complex_double>;
static_assert(std::is_same_v<typename split_linear_batch_selection::algorithm_type,
                             poly::algorithm::horner_t>);
static_assert(split_linear_batch_selection::lanes ==
              poly::detail::clamp_batch_lane_count<double>(4));

// The first matching Knuth row cannot evaluate a real argument. Continue to
// Horner, then stop before instantiating the invalid strategy after it.
namespace lazy_selection {
namespace d = poly::detail;
using subject = floating_t<4>;
constexpr auto invalid_strategy = static_cast<d::strategy_category>(999);
using scalar_key = d::selection_key<subject, double, poly::evaluation_intent::latency>;
static_assert(!d::tuning_table<>::try_select_valid_choice<scalar_key, subject, double>());
using scalar_table = d::tuning_table<
    d::floating_latency_row(0, d::any_degree, d::strategy_category::knuth, 0),
    d::floating_latency_row(0, d::any_degree, d::strategy_category::horner, 0),
    d::floating_latency_row(0, d::any_degree, invalid_strategy, 0)>;
static_assert(scalar_table::try_select_valid_choice<scalar_key, subject, double>()
                  ->strategy == d::strategy_category::horner);
using batch_key = d::batch_selection_key<subject, double,
                                        poly::evaluation_intent::throughput>;
using batch_table = d::tuning_table<
    d::floating_throughput_row(64, 0, d::any_degree,
                              d::strategy_category::knuth, 0, 1, 4),
    d::floating_throughput_row(64, 0, d::any_degree,
                              d::strategy_category::horner, 0, 1, 4),
    d::floating_throughput_row(64, 0, d::any_degree, invalid_strategy, 0, 1, 4)>;
static_assert(batch_table::try_select_batch_choice<batch_key, subject, double>()
                  ->algorithm.strategy == d::strategy_category::horner);
} // namespace lazy_selection

template <poly::detail::tuning_row Row, poly::detail::evaluation_intent Intent,
          int ElementBits, int Degree>
[[nodiscard]] consteval auto measured_real_row_matches() -> bool {
  return Row.coeff == poly::detail::value_category::floating_real &&
         Row.var == poly::detail::value_category::floating_real &&
         Row.storage == poly::detail::storage_category::any &&
         Row.intent == Intent && Row.first_degree <= Degree &&
         Degree < Row.last_degree &&
         (Row.coeff_bits == poly::detail::any_bits ||
          Row.coeff_bits == ElementBits) &&
         (Row.var_bits == poly::detail::any_bits ||
          Row.var_bits == ElementBits) &&
         Row.shape == poly::detail::coefficient_shape::any &&
         ((Intent == poly::detail::evaluation_intent::throughput &&
           ((Row.lanes == 1 && Row.unroll == 1) ||
            ((Row.lanes == 2 || Row.lanes == 4 || Row.lanes == 8) &&
             (Row.unroll == 1 || Row.unroll == 2 || Row.unroll == 4 ||
              Row.unroll == 8)))) ||
          (Intent == poly::detail::evaluation_intent::latency &&
           Row.lanes == poly::detail::any_lanes));
}

template <poly::detail::tuning_row Row, int ElementBits, int Degree>
[[nodiscard]] consteval auto measured_complex_row_matches() -> bool {
  return Row.coeff == poly::detail::value_category::complex_floating &&
         Row.var == poly::detail::value_category::complex_floating &&
         Row.storage == poly::detail::storage_category::any &&
         Row.intent == poly::detail::evaluation_intent::latency &&
         Row.first_degree <= Degree && Degree < Row.last_degree &&
         (Row.coeff_bits == poly::detail::any_bits ||
          Row.coeff_bits == ElementBits) &&
         (Row.var_bits == poly::detail::any_bits ||
          Row.var_bits == ElementBits) &&
         Row.lanes == poly::detail::any_lanes &&
         Row.shape == poly::detail::coefficient_shape::any;
}

template <poly::detail::tuning_row Row>
[[nodiscard]] consteval auto semantic_row_matches(
    poly::detail::value_category coeff, poly::detail::value_category var,
    poly::detail::storage_category storage, int first_degree, int last_degree,
    poly::detail::strategy_category strategy,
    poly::detail::coefficient_shape shape = poly::detail::coefficient_shape::any)
    -> bool {
  return Row.coeff == coeff && Row.var == var && Row.storage == storage &&
         Row.first_degree == first_degree && Row.last_degree == last_degree &&
         Row.strategy == strategy &&
         (shape == poly::detail::coefficient_shape::any || Row.shape == shape);
}

template <typename Table> struct table_traits;
template <poly::detail::tuning_row... Rows>
struct table_traits<poly::detail::tuning_table<Rows...>> {
  template <poly::detail::evaluation_intent Intent, int ElementBits, int Degree>
  [[nodiscard]] static consteval auto measured_real_match_count() -> int {
    return (0 + ... +
            (measured_real_row_matches<Rows, Intent, ElementBits, Degree>() ? 1
                                                                          : 0));
  }

  template <int ElementBits, int Degree>
  [[nodiscard]] static consteval auto measured_complex_match_count() -> int {
    return (0 + ... +
            (measured_complex_row_matches<Rows, ElementBits, Degree>() ? 1
                                                                      : 0));
  }

  [[nodiscard]] static consteval auto semantic_row_count(
      poly::detail::value_category coeff, poly::detail::value_category var,
      poly::detail::storage_category storage, int first_degree, int last_degree,
      poly::detail::strategy_category strategy,
      poly::detail::coefficient_shape shape = poly::detail::coefficient_shape::any)
      -> int {
    return (0 + ... + (semantic_row_matches<Rows>(
                           coeff, var, storage, first_degree, last_degree,
                           strategy, shape)
                           ? 1
                           : 0));
  }

  template <poly::detail::evaluation_intent Intent, int ElementBits, int... Degree>
  [[nodiscard]] static consteval auto measured_real_covers_exactly_once(
      std::integer_sequence<int, Degree...>) -> bool {
    return ((measured_real_match_count<Intent, ElementBits, Degree>() == 1) &&
            ...);
  }

  template <poly::detail::evaluation_intent Intent, int ElementBits,
            int... Degree>
  [[nodiscard]] static consteval auto measured_real_covers_at_most_once(
      std::integer_sequence<int, Degree...>) -> bool {
    return ((measured_real_match_count<Intent, ElementBits, Degree>() <= 1) &&
            ...);
  }

  template <int ElementBits, int... Degree>
  [[nodiscard]] static consteval auto measured_complex_covers_exactly_once(
      std::integer_sequence<int, Degree...>) -> bool {
    return ((measured_complex_match_count<ElementBits, Degree>() == 1) && ...);
  }

  template <int ProfileNativeBytes>
  [[nodiscard]] static consteval auto throughput_rows_fit_profile_width()
      -> bool {
    return (... &&
            (Rows.intent != poly::detail::evaluation_intent::throughput ||
             Rows.coeff != poly::detail::value_category::floating_real ||
             (Rows.lanes > 0 && Rows.coeff_bits > 0 &&
              Rows.lanes * Rows.coeff_bits <=
                  ProfileNativeBytes * CHAR_BIT)));
  }
};

template <target::profile Profile>
[[nodiscard]] consteval auto measured_rows_are_total() -> bool {
  using table = typename poly::detail::profile_tuning<Profile>::table;
  using traits = table_traits<typename table::measured_table>;
  return traits::template measured_real_covers_exactly_once<
             poly::detail::evaluation_intent::latency, 32>(
             std::make_integer_sequence<int, 128>{}) &&
         traits::template measured_real_covers_exactly_once<
             poly::detail::evaluation_intent::latency, 64>(
             std::make_integer_sequence<int, 128>{}) &&
         traits::template measured_real_covers_exactly_once<
             poly::detail::evaluation_intent::throughput, 32>(
             std::make_integer_sequence<int, 128>{}) &&
         traits::template measured_real_covers_exactly_once<
             poly::detail::evaluation_intent::throughput, 64>(
             std::make_integer_sequence<int, 128>{}) &&
         traits::template measured_complex_covers_exactly_once<32>(
             std::make_integer_sequence<int, 128>{}) &&
         traits::template measured_complex_covers_exactly_once<64>(
             std::make_integer_sequence<int, 128>{});
}

template <target::profile Profile>
[[nodiscard]] consteval auto partial_measured_rows_are_nonoverlapping() -> bool {
  using table = typename poly::detail::profile_tuning<Profile>::table;
  using traits = table_traits<typename table::measured_table>;
  return traits::template measured_real_covers_exactly_once<
             poly::detail::evaluation_intent::latency, 32>(
             std::make_integer_sequence<int, 128>{}) &&
         traits::template measured_real_covers_exactly_once<
             poly::detail::evaluation_intent::latency, 64>(
             std::make_integer_sequence<int, 128>{}) &&
         traits::template measured_real_covers_at_most_once<
             poly::detail::evaluation_intent::throughput, 32>(
             std::make_integer_sequence<int, 128>{}) &&
         traits::template measured_real_covers_at_most_once<
             poly::detail::evaluation_intent::throughput, 64>(
             std::make_integer_sequence<int, 128>{}) &&
         traits::template measured_complex_covers_exactly_once<32>(
             std::make_integer_sequence<int, 128>{}) &&
         traits::template measured_complex_covers_exactly_once<64>(
             std::make_integer_sequence<int, 128>{});
}

template <target::profile Profile, int ProfileNativeBytes>
[[nodiscard]] consteval auto throughput_rows_fit_profile_width() -> bool {
  using table = typename poly::detail::profile_tuning<Profile>::table;
  using traits = table_traits<typename table::measured_table>;
  return traits::template throughput_rows_fit_profile_width<
      ProfileNativeBytes>();
}

template <target::profile Profile>
[[nodiscard]] consteval auto semantic_rows_are_stable() -> bool {
  using table = typename poly::detail::profile_tuning<Profile>::table;
  using traits = table_traits<typename table::semantic_table>;
  constexpr auto floating_real = poly::detail::value_category::floating_real;
  constexpr auto integral_real = poly::detail::value_category::integral_real;
  constexpr auto complex_floating =
      poly::detail::value_category::complex_floating;
  constexpr auto any_storage = poly::detail::storage_category::any;
  constexpr auto static_pack = poly::detail::storage_category::static_pack;
  constexpr auto horner = poly::detail::strategy_category::horner;
  constexpr auto knuth = poly::detail::strategy_category::knuth;
  constexpr auto motzkin = poly::detail::strategy_category::motzkin;
  constexpr auto motzkin_safe =
      poly::detail::coefficient_shape::motzkin_safe;

  return traits::semantic_row_count(floating_real, floating_real, static_pack, 4,
                                    5, motzkin, motzkin_safe) == 2 &&
         traits::semantic_row_count(floating_real, complex_floating, any_storage,
                                    0, 4, horner) == 2 &&
         traits::semantic_row_count(floating_real, complex_floating, any_storage,
                                    4, poly::detail::any_degree, knuth) == 2 &&
         traits::semantic_row_count(integral_real, complex_floating, any_storage,
                                    0, 4, horner) == 2 &&
         traits::semantic_row_count(integral_real, complex_floating, any_storage,
                                    4, poly::detail::any_degree, knuth) == 2;
}

static_assert(measured_rows_are_total<target::profile::generic>());
static_assert(measured_rows_are_total<target::profile::x86_intel_coffee_lake>());
static_assert(measured_rows_are_total<target::profile::x86_intel_icelake_avx512>());
static_assert(measured_rows_are_total<target::profile::x86_amd_zen3>());
static_assert(partial_measured_rows_are_nonoverlapping<
              target::profile::x86_amd_zen2>());
static_assert(partial_measured_rows_are_nonoverlapping<
              target::profile::arm64_generic>());
static_assert(throughput_rows_fit_profile_width<
              target::profile::x86_intel_coffee_lake, 32>());
static_assert(throughput_rows_fit_profile_width<
              target::profile::x86_intel_icelake_avx512, 64>());
static_assert(throughput_rows_fit_profile_width<
              target::profile::x86_amd_zen3, 32>());
static_assert(throughput_rows_fit_profile_width<
              target::profile::x86_amd_zen2, 32>());
static_assert(throughput_rows_fit_profile_width<
              target::profile::arm64_generic, 16>());
static_assert(semantic_rows_are_stable<target::profile::generic>());
static_assert(semantic_rows_are_stable<target::profile::x86_intel_coffee_lake>());
static_assert(semantic_rows_are_stable<target::profile::x86_intel_icelake_avx512>());
static_assert(semantic_rows_are_stable<target::profile::x86_amd_zen3>());
static_assert(semantic_rows_are_stable<target::profile::x86_amd_zen2>());
static_assert(semantic_rows_are_stable<target::profile::arm64_generic>());

using zen2_unmeasured_double_batch = poly::selected_batch_t_for<
    target::profile::x86_amd_zen2, floating_t<20>, double>;
static_assert(std::same_as<typename zen2_unmeasured_double_batch::algorithm_type,
                           poly::algorithm::horner_t>);
static_assert(zen2_unmeasured_double_batch::lanes ==
              poly::detail::default_batch_lane_count_for<floating_t<20>,
                                                         double>());
static_assert(zen2_unmeasured_double_batch::unroll ==
              poly::detail::default_batch_unroll);

using arm_unmeasured_float_batch = poly::selected_batch_t_for<
    target::profile::arm64_generic, poly::polynomial_t<float, 4>, float>;
static_assert(std::same_as<typename arm_unmeasured_float_batch::algorithm_type,
                           poly::algorithm::horner_t>);
static_assert(arm_unmeasured_float_batch::unroll ==
              poly::detail::default_batch_unroll);

using arm_unmeasured_double_batch = poly::selected_batch_t_for<
    target::profile::arm64_generic, floating_t<12>, double>;
static_assert(std::same_as<typename arm_unmeasured_double_batch::algorithm_type,
                           poly::algorithm::horner_t>);
static_assert(arm_unmeasured_double_batch::unroll ==
              poly::detail::default_batch_unroll);

template <int N> [[nodiscard]] consteval auto check_degree_selection() {
  using static_floating_t = decltype(static_floating_poly<N>());
  using runtime_floating_t = poly::polynomial_t<double, N>;
  using integral_t = poly::polynomial_t<std::int64_t, N>;
  using modular_t = poly::polynomial_t<std::uint32_t, N>;
  using complex_t = poly::polynomial_t<std::complex<double>, N>;
  using z_t = std::complex<double>;

  if constexpr (N == 4) {
    static_assert(selects<static_floating_t, double, poly::algorithm::motzkin_t>);
  }

  static_assert(selects<integral_t, std::int64_t, poly::algorithm::horner_t>);
  static_assert(selects<modular_t, std::uint32_t, poly::algorithm::horner_t>);
  static_assert(selects<complex_t, double, poly::algorithm::horner_t>);

  using expected_complex = std::conditional_t<
      (N < 4), poly::algorithm::horner_t, poly::algorithm::knuth_t>;
  static_assert(selects<runtime_floating_t, z_t, expected_complex>);
  static_assert(selects<static_floating_t, z_t, expected_complex>);
  static_assert(selects<integral_t, z_t, expected_complex>);
  static_assert(selects<modular_t, z_t, expected_complex>);
  using batch = poly::selected_batch_t_for<target::profile::generic,
                                            runtime_floating_t, z_t>;
  static_assert(std::same_as<typename batch::algorithm_type, expected_complex>);
  return true;
}

template <int... N>
[[nodiscard]] consteval auto check_selection(std::integer_sequence<int, N...>) {
  return (check_degree_selection<N>() and ...);
}
static_assert(check_selection(std::make_integer_sequence<int, 15>{}));

template <std::size_t I, typename Return, typename P, typename Var>
[[nodiscard]] constexpr auto reference_horner_impl(P const &p, Var const &x,
                                                   Return const &accum)
    -> Return {
  if constexpr (I == static_cast<std::size_t>(P::degree + 1)) {
    return accum;
  } else {
    return reference_horner_impl<I + 1, Return>(
        p, x,
        (accum * x) + static_cast<Return>(p[I]));
  }
}

template <typename Return, typename P, typename Var>
  requires poly::detail::coefficient_polynomial_subject<P>
[[nodiscard]] constexpr auto reference_horner(P const &p, Var const &x)
    -> Return {
  return reference_horner_impl<1, Return>(p, x,
                                          static_cast<Return>(p[0]));
}

template <typename T>
[[nodiscard]] constexpr auto close_enough(T const &a, T const &b) -> bool { return a == b; }
[[nodiscard]] auto close_enough(double a, double b) -> bool { return std::abs(a - b) <= 1e-10; }
[[nodiscard]] auto close_enough(std::complex<double> a, std::complex<double> b) -> bool { return std::abs(a - b) <= 1e-9; }

template <int N> [[nodiscard]] constexpr auto check_degree_values() -> bool {
  auto const static_floating = static_floating_poly<N>();
  auto const runtime_floating = dev::iota_poly<double, N>();
  auto const integral = dev::iota_poly<std::int64_t, N>();
  auto const modular = dev::iota_poly<std::uint32_t, N>();
  auto const complex_coeff = dev::iota_poly<std::complex<double>, N>({1.0, -0.25}, {0.5, 0.125});
  auto const x = 0.875;
  auto const i = std::int64_t{2};
  auto const u = std::uint32_t{7};
  auto const z = std::complex<double>{0.75, -0.3125};
  return close_enough(static_floating(x), reference_horner<double>(static_floating, x)) and
         close_enough(runtime_floating(x), reference_horner<double>(runtime_floating, x)) and
         close_enough(integral(i), reference_horner<std::int64_t>(integral, i)) and
         close_enough(modular(u), reference_horner<std::uint32_t>(modular, u)) and
         close_enough(complex_coeff(x), reference_horner<std::complex<double>>(complex_coeff, x)) and
         close_enough(static_floating(z), reference_horner<std::complex<double>>(static_floating, z)) and
         close_enough(runtime_floating(z), reference_horner<std::complex<double>>(runtime_floating, z)) and
         close_enough(integral(z), reference_horner<std::complex<double>>(integral, z)) and
         close_enough(modular(z), reference_horner<std::complex<double>>(modular, z)) and
         close_enough(complex_coeff(z), reference_horner<std::complex<double>>(complex_coeff, z));
}

template <int... N>
[[nodiscard]] constexpr auto check_values(std::integer_sequence<int, N...>) { return (check_degree_values<N>() and ...); }
} // namespace

int main() {
  ut::test("automatic_low_degree_selection_matrix") = [] {
    ut::expect(check_values(std::make_integer_sequence<int, 15>{}));
  };
}
