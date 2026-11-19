#include <array>
#include <boost/ut.hpp>
#include <cmath>
#include <functional>
#include <polygnition/knuth_eve.hpp>
#include <polygnition/prepared.hpp>
#include <string>
#include <utility>
#include <vector>

namespace poly = polygnition::polynomial;
namespace ut = boost::ut;

namespace polygnition::test {
struct partial_scheme_algorithm {};
struct one_way_algorithm {};

struct one_way_representation {
  polynomial::polynomial_t<double, 2> coefficients;
};

inline auto one_way_prepare_count = 0;

template <typename P>
[[nodiscard]] constexpr auto tag_invoke(polynomial::evaluate_t,
                                        partial_scheme_algorithm, P const &p,
                                        double x) {
  return polynomial::evaluate(polynomial::horner, p, x) + 7.0;
}
} // namespace polygnition::test

namespace polygnition::polynomial {
template <>
struct evaluation_scheme<polygnition::test::partial_scheme_algorithm> {
  using scheme_marker = void;
};

template <> struct evaluation_scheme<polygnition::test::one_way_algorithm> {
  using scheme_marker = void;

  [[nodiscard]] static auto prepare(polygnition::test::one_way_algorithm,
                                    polynomial_t<double, 2> const &p) {
    ++polygnition::test::one_way_prepare_count;
    return polygnition::test::one_way_representation{p};
  }

  template <typename, typename Var>
  using compute_type = detail::coefficient_embedding_t<double, Var>;

  template <typename Compute, typename Var>
  [[nodiscard]] static constexpr auto
  eval(polygnition::test::one_way_representation const &rep, Var const &x) {
    return detail::evaluation_scheme_impl<algorithm::horner_t>::template eval<
        Compute>(rep.coefficients, x);
  }
};
} // namespace polygnition::polynomial

namespace {
using quadratic = poly::polynomial_t<double, 2>;
using quartic = poly::polynomial_t<double, 4>;
using quintic = poly::polynomial_t<double, 5>;
using generic_tuned =
    poly::algorithm::tuned_t<polygnition::target::profile::generic>;

template <typename P>
concept can_borrow_temporary = requires { poly::borrow(poly::horner, P{}); };

template <typename P>
concept can_make_borrowed_temporary = requires { poly::borrowed(P{}); };

template <typename P>
concept can_make_borrowed_xvalue =
    requires(P &p) { poly::borrowed(std::move(p)); };

template <typename P>
concept can_make_borrowed_const_xvalue =
    requires(P const &p) { poly::borrowed(std::move(p)); };

template <typename P>
concept can_make_borrowed_lvalue = requires(P &p) { poly::borrowed(p); };

template <typename P>
concept can_make_borrowed_const_lvalue =
    requires(P const &p) { poly::borrowed(p); };

template <typename Algorithm, typename P>
concept can_prepare =
    requires(Algorithm algorithm, P p) { poly::prepare(algorithm, p); };

template <typename Algorithm, typename P>
concept can_bound_source = requires(Algorithm algorithm, P const &p) {
  poly::error_bound(algorithm, p, 1.0);
};

template <typename Context>
concept can_prepare_quintic_for = requires(quintic p, Context context) {
  poly::prepare(generic_tuned{}, p, context);
};

template <typename Evaluator, typename Output>
concept can_batch_as =
    requires(Evaluator const &evaluator, std::array<double, 2> const &input,
             std::array<Output, 2> &output) {
      evaluator(poly::batch_input(input), poly::batch_output(output));
    };

template <typename Evaluator>
concept can_float_batch =
    requires(Evaluator const &evaluator, std::array<float, 2> const &input,
             std::array<float, 2> &output) {
      evaluator(poly::batch_input(input), poly::batch_output(output));
    };

template <typename Evaluator, typename Output>
concept can_split_batch_as =
    requires(Evaluator const &evaluator, std::array<double, 2> const &real,
             std::array<double, 2> const &imag, std::array<Output, 2> &out_real,
             std::array<Output, 2> &out_imag) {
      evaluator(poly::split_complex_input(real, imag),
                poly::split_complex_output(out_real, out_imag));
    };

static_assert(!can_borrow_temporary<quadratic>);
static_assert(!can_make_borrowed_temporary<quadratic>);
static_assert(!can_make_borrowed_xvalue<quadratic>);
static_assert(!can_make_borrowed_const_xvalue<quadratic>);
static_assert(can_make_borrowed_lvalue<quadratic>);
static_assert(can_make_borrowed_const_lvalue<quadratic>);
static_assert(std::same_as<
              decltype(poly::borrowed(std::declval<quadratic &>())),
              poly::borrowed_t<quadratic>>);
static_assert(std::same_as<
              decltype(poly::borrowed(std::declval<quadratic const &>())),
              poly::borrowed_t<quadratic>>);
static_assert(can_prepare<poly::algorithm::horner_t, quadratic>);
static_assert(can_prepare<poly::algorithm::motzkin_t, quartic>);
static_assert(!can_prepare<poly::algorithm::motzkin_t, quadratic>);
static_assert(!can_bound_source<polygnition::test::one_way_algorithm,
                                quadratic>);
static_assert(can_prepare_quintic_for<
              poly::evaluation_context<polygnition::lanes<double, 4>>>);
static_assert(
    can_prepare_quintic_for<
        poly::evaluation_context<double, poly::evaluation_intent::throughput>>);
static_assert(
    !can_prepare_quintic_for<poly::evaluation_context<
        polygnition::lanes<double, 4>, poly::evaluation_intent::throughput>>);

constexpr auto static_quadratic = poly::literal<1.0, -2.0, 3.0>();
constexpr auto static_bound = poly::bind(poly::automatic, static_quadratic);
constexpr auto static_prepared = poly::prepare(poly::horner, static_quadratic);
static_assert(sizeof(static_bound) == 1);
static_assert(sizeof(static_prepared) == 1);
static_assert(static_bound(0.25) == static_prepared(0.25));

using real_batch_evaluator =
    decltype(poly::prepare(generic_tuned{}, poly::polynomial_t<double, 20>{},
                           poly::for_throughput_argument<double>));
using split_batch_evaluator = decltype(poly::prepare(
    generic_tuned{}, poly::polynomial_t<double, 12>{},
    poly::for_throughput_argument<polygnition::split_complex<double>>));
static_assert(can_batch_as<real_batch_evaluator, double>);
static_assert(!can_batch_as<real_batch_evaluator, std::string>);
static_assert(!can_float_batch<real_batch_evaluator>);
static_assert(can_split_batch_as<split_batch_evaluator, double>);
static_assert(!can_split_batch_as<split_batch_evaluator, std::string>);

template <typename Evaluator, typename PointEvaluator>
void expect_pointwise_map(Evaluator const &evaluator,
                          std::vector<double> const &input,
                          PointEvaluator const &point_evaluator) {
  auto output = std::vector<double>(input.size());
  (void)evaluator(poly::batch_input(input), poly::batch_output(output));
  for (auto i = std::size_t{}; i < input.size(); ++i) {
    ut::expect(output[i] == point_evaluator(input[i]));
  }
}
} // namespace

int main() {
  constexpr auto selected = poly::prepare(generic_tuned{}, static_quadratic);
  constexpr auto explicit_point = poly::prepare(
      generic_tuned{}, static_quadratic, poly::for_argument<double>);
  static_assert(std::same_as<decltype(selected), decltype(explicit_point)>);
  static_assert(selected(0.25) == static_quadratic(0.25));

  ut::test("storage is independent of evaluator semantics") = [] {
    auto p = quadratic{1.0, -2.0, 3.0};
    auto const owned = poly::bind(poly::horner, p);
    auto const view = poly::borrow(poly::horner, p);
    auto const prepared_view = poly::prepare(poly::horner, poly::borrowed(p));
    auto const before = p(0.25);

    static_assert(sizeof(owned) == sizeof(p));
    static_assert(sizeof(view) == sizeof(decltype(&p)));
    static_assert(sizeof(prepared_view) == sizeof(decltype(&p)));

    p.coeff<0>() = 7.0;
    ut::expect(owned(0.25) == before);
    ut::expect(view(0.25) == p(0.25));
    ut::expect(prepared_view(0.25) == p(0.25));
  };

  ut::test("transformed borrowed input is prepared once") = [] {
    auto p = quartic{2.0, -5.0, 7.0, -11.0, 13.0};
    auto const expected = poly::evaluate(poly::horner, p, 0.375);
    auto const evaluator = poly::prepare(poly::motzkin, poly::borrowed(p));

    p = {};
    ut::expect(ut::approx(evaluator(0.375), expected, 1e-12));
    ut::expect(poly::error_bound(evaluator, 1.0) >= 0.0);
  };

  ut::test("preprocessed values remain ordinary prepared inputs") = [] {
    constexpr auto p = poly::literal<2.0, 3.0, 4.0, -7.0, -70.0, -29.0>();
    constexpr auto pre = poly::preprocess_knuth_eve(p, std::array{5.0, -7.0});
    constexpr auto evaluator = poly::prepare(poly::knuth_eve, pre);
    static_assert(evaluator(0.25) == pre(0.25));
  };

  ut::test("every retained schedule is the same pointwise map") = [] {
    auto const p = poly::polynomial_t<double, 20>{
        0.25, -0.5, 0.75, -1.0, 1.25, -1.5, 1.75, -2.0, 2.25, -2.5, 2.75,
        -3.0, 3.25, -3.5, 3.75, -4.0, 4.25, -4.5, 4.75, -5.0, 5.25};
    auto const prepared = poly::prepare(generic_tuned{}, p,
                                        poly::for_throughput_argument<double>);
    auto const bound = poly::bind(poly::automatic, p);
    // Automatic latency and throughput may select different recurrences.
    // Compare batches exactly with the point evaluator of their selected plan.
    using batch_algorithm =
        typename poly::selected_batch_t<decltype(p), double>::algorithm_type;
    auto const bound_point = poly::bind(batch_algorithm{}, p);

    for (auto const size : {0, 1, 3, 4, 5, 7, 8, 9, 17}) {
      auto input = std::vector<double>(static_cast<std::size_t>(size));
      for (auto i = std::size_t{}; i < input.size(); ++i) {
        input[i] = static_cast<double>(i) / 16.0 - 0.5;
      }
      expect_pointwise_map(prepared, input, prepared);
      expect_pointwise_map(bound, input, bound_point);
    }
  };

  ut::test("split layout is a codec for the same scalar map") = [] {
    auto const p =
        poly::polynomial_t<double, 5>{1.0, -2.0, 3.0, -4.0, 5.0, -6.0};
    auto const evaluator = poly::prepare(
        generic_tuned{}, p,
        poly::for_throughput_argument<polygnition::split_complex<double>>);
    auto const real = std::array{-0.75, -0.25, 0.0, 0.25, 0.75};
    auto const imag = std::array{0.5, -0.5, 0.25, -0.25, 0.125};
    auto out_real = std::array<double, real.size()>{};
    auto out_imag = std::array<double, real.size()>{};

    (void)evaluator(poly::split_complex_input(real, imag),
                    poly::split_complex_output(out_real, out_imag));
    for (auto i = std::size_t{}; i < real.size(); ++i) {
      auto const expected =
          evaluator(polygnition::split_complex<double>{real[i], imag[i]});
      ut::expect(out_real[i] == expected.real);
      ut::expect(out_imag[i] == expected.imag);
    }
  };

  ut::test("partial schemes retain their direct customization") = [] {
    auto const p = quadratic{1.0, -2.0, 3.0};
    auto const evaluator =
        poly::bind(polygnition::test::partial_scheme_algorithm{}, p);
    expect_pointwise_map(evaluator, {-0.5, 0.0, 0.5, 1.0}, evaluator);
  };

  ut::test("one-way preparation is reused by scalar and batch calls") = [] {
    auto const p = quadratic{0.1, -0.2, 0.3};
    polygnition::test::one_way_prepare_count = 0;
    auto const evaluator =
        poly::prepare(polygnition::test::one_way_algorithm{}, p);
    auto const prepared_bound = poly::error_bound(evaluator, 1.0);

    expect_pointwise_map(evaluator, {-0.75, -0.25, 0.0, 0.5, 1.0}, evaluator);
    auto const x = 0.37;
    auto const got = evaluator(x);
    auto const oracle =
        (static_cast<long double>(p[0]) * static_cast<long double>(x) +
         static_cast<long double>(p[1])) *
            static_cast<long double>(x) +
        static_cast<long double>(p[2]);
    ut::expect(std::isfinite(prepared_bound));
    ut::expect(std::abs(static_cast<long double>(got) - oracle) <=
               prepared_bound);
    ut::expect(polygnition::test::one_way_prepare_count == 1);
  };
}
