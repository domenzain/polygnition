#include <array>
#include <boost/ut.hpp>
#include <polygnition/prepared.hpp>
#include <type_traits>

namespace poly = polygnition::polynomial;
namespace ut = boost::ut;

namespace embedding_test {
// Only the operation Horner needs is supplied. There is no multiplication,
// common_type, polynomial-subject trait, or closed-ring marker for this domain.
template <int Limit> struct argument {
  double value;
};

template <int Stage, int Limit> struct state {
  double value{};
  constexpr state() = default;
  constexpr state(double coefficient) : value(coefficient) {}
};

template <int Stage, int Limit>
  requires(Stage < Limit)
constexpr auto tag_invoke(polygnition::fma_t, state<Stage, Limit> accum,
                          argument<Limit> x, state<0, Limit> coeff)
    -> state<Stage + 1, Limit> {
  return {accum.value * x.value + coeff.value};
}
struct immutable_argument {
  double value;
};
struct immutable_value {
  double const value;
  constexpr immutable_value(double c) : value(c) {}
};
constexpr auto tag_invoke(polygnition::fma_t, immutable_value a,
                          immutable_argument x, immutable_value c)
    -> immutable_value {
  return {a.value * x.value + c.value};
}
struct zero_argument {};
constexpr auto tag_invoke(polygnition::fma_t, immutable_value const &,
                          zero_argument, immutable_value const &coeff)
    -> immutable_value const & {
  return coeff;
}
} // namespace embedding_test

namespace polygnition::polynomial {
template <int Limit>
struct coefficient_embedding_traits<double, embedding_test::argument<Limit>> {
  using type = embedding_test::state<0, Limit>;
};
template <>
struct coefficient_embedding_traits<double,
                                    embedding_test::immutable_argument> {
  using type = embedding_test::immutable_value;
};
template <>
struct coefficient_embedding_traits<double, embedding_test::zero_argument> {
  using type = embedding_test::immutable_value;
};
} // namespace polygnition::polynomial

namespace {
using namespace embedding_test;
constexpr auto p = poly::polynomial_t{2.0, -3.0, 4.0, 5.0};
constexpr auto result = poly::evaluate(poly::horner, p, argument<3>{2.0});
static_assert(std::same_as<decltype(result), state<3, 3> const>);
static_assert(result.value == 17.0);
static_assert(
    std::same_as<decltype(poly::evaluate(poly::horner, p, zero_argument{})),
                 immutable_value>);
static_assert(poly::evaluate(poly::horner, p, zero_argument{}).value == 5.0);
static_assert(!std::is_copy_assignable_v<immutable_value>);
static_assert(poly::evaluate(poly::horner, p, immutable_argument{2.0}).value ==
              17.0);
static_assert(
    std::same_as<poly::detail::eval_result_t<decltype(p), argument<3>>,
                 state<3, 3>>);
static_assert(poly::evaluate(p, argument<3>{2.0}).value == 17.0);
static_assert(poly::prepare(poly::horner, p)(argument<3>{2.0}).value == 17.0);

// A later unsupported step must be a failed constraint, not a compiler error.
template <typename Algorithm, typename P, typename X>
concept evaluable = requires(Algorithm algorithm, P const &coefficients, X x) {
  poly::evaluate(algorithm, coefficients, x);
};
static_assert(!evaluable<poly::algorithm::horner_t, decltype(p), argument<2>>);
static_assert(!evaluable<decltype(poly::automatic), decltype(p), argument<2>>);
static_assert(poly::evaluate(poly::horner, poly::polynomial_t{7.0},
                             argument<0>{2.0})
                  .value == 7.0);

struct changes_after_first {
  constexpr auto operator()(int a, std::integral_constant<std::size_t, 0>) const
      -> int {
    return a + 1;
  }
  constexpr auto operator()(int a, std::integral_constant<std::size_t, 1>) const
      -> long long {
    return 10000000000LL + a;
  }
  constexpr auto operator()(long long a,
                            std::integral_constant<std::size_t, 2>) const
      -> long long {
    return a + 1;
  }
};
constexpr auto changed = poly::detail::indexed_fold(
    0, changes_after_first{}, std::make_index_sequence<3>{});
static_assert(std::same_as<decltype(changed), long long const>);
static_assert(changed == 10000000002LL);
// The result query uses the same cv/ref qualifications as execution.
struct qualified_step {
  constexpr auto operator()(int &, std::integral_constant<std::size_t, 0>) const
      -> long long {
    return 10000000000LL;
  }
  constexpr auto operator()(int const &,
                            std::integral_constant<std::size_t, 0>) const
      -> short {
    return 0;
  }
  constexpr auto operator()(int &, std::integral_constant<std::size_t, 0>)
      -> float {
    return 0;
  }
};
constexpr auto qualified = poly::detail::indexed_fold(
    0, qualified_step{}, std::make_index_sequence<1>{});
static_assert(std::same_as<decltype(qualified), long long const>);
static_assert(qualified == 10000000000LL);
struct reference_step {
  template <typename Index>
  constexpr auto operator()(int const &accum, Index) const -> int const & {
    return accum;
  }
};
static_assert(
    std::same_as<decltype(poly::detail::indexed_fold(
                     7, reference_step{}, std::make_index_sequence<3>{})),
                 int>);
static_assert(poly::detail::indexed_fold(7, reference_step{},
                                         std::make_index_sequence<3>{}) == 7);
struct void_step {
  template <typename Index> constexpr void operator()(int, Index) const {}
};
template <typename Step>
concept foldable = requires {
  poly::detail::indexed_fold(0, Step{}, std::make_index_sequence<1>{});
};
static_assert(!foldable<void_step>);
} // namespace

int main() {
  ut::test("embedding_composes_with_preparation_and_batching") = [] {
    using namespace embedding_test;
    auto const prepared =
        poly::prepare(poly::automatic, p, poly::for_argument<argument<3>>);
    std::array const inputs{argument<3>{0.0}, argument<3>{1.0},
                            argument<3>{2.0}};
    std::array<state<3, 3>, 3> outputs{};
    (void)poly::evaluate(poly::horner, p, std::span<argument<3> const>{inputs},
                         std::span<state<3, 3>>{outputs});
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      ut::expect(outputs[i].value == p(inputs[i].value));
      ut::expect(prepared(inputs[i]).value == outputs[i].value);
    }
  };
}
