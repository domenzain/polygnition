#include <boost/ut.hpp>
#include <complex>
#include <concepts>
#include <cstdint>
#include <polygnition/arithmetic.hpp>
#include <polygnition/taylor.hpp>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace poly = polygnition::polynomial;
namespace ut = boost::ut;

template <typename P, typename S>
concept scalar_divisible = requires(P p, S s) { p / s; };

template <typename U, typename F>
concept polynomial_divisible = requires(U u, F f) { poly::divide(u, f); };

template <typename P>
concept polynomial_negatable = requires(P p) { -p; };

template <typename P>
concept polynomial_trimmable = requires(P p) { poly::trim(p); };

template <typename P, typename S>
concept scalar_addable = requires(P p, S s) {
  p + s;
  s + p;
};

template <typename P, typename S>
concept scalar_subtractable = requires(P p, S s) {
  p - s;
  s - p;
};

template <typename P, typename S>
concept scalar_multipliable = requires(P p, S s) {
  p * s;
  s * p;
};

struct minimal_ring {
  int value{};

  friend constexpr auto operator==(minimal_ring, minimal_ring)
      -> bool = default;

  friend constexpr auto operator+(minimal_ring lhs, minimal_ring rhs)
      -> minimal_ring {
    return {lhs.value + rhs.value};
  }

  friend constexpr auto operator-(minimal_ring lhs, minimal_ring rhs)
      -> minimal_ring {
    return {lhs.value - rhs.value};
  }

  friend constexpr auto operator-(minimal_ring value) -> minimal_ring {
    return {-value.value};
  }

  friend constexpr auto operator*(minimal_ring lhs, minimal_ring rhs)
      -> minimal_ring {
    return {lhs.value * rhs.value};
  }
};

static_assert(polygnition::closed_ring<minimal_ring>);

struct additive_group_coefficient {
  int value{};

  friend constexpr auto operator==(additive_group_coefficient,
                                   additive_group_coefficient)
      -> bool = default;

  friend constexpr auto operator+(additive_group_coefficient lhs,
                                  additive_group_coefficient rhs)
      -> additive_group_coefficient {
    return {lhs.value + rhs.value};
  }

  friend constexpr auto operator-(additive_group_coefficient lhs,
                                  additive_group_coefficient rhs)
      -> additive_group_coefficient {
    return {lhs.value - rhs.value};
  }

  friend constexpr auto operator-(additive_group_coefficient value)
      -> additive_group_coefficient {
    return {-value.value};
  }
};

static_assert(!polygnition::closed_ring<additive_group_coefficient>);

// Negation receives a materialized coefficient, so mutable/rvalue overloads
// remain usable when coefficient traversal is shared with other operations.
struct mutable_negation_coefficient {
  int value{};
  constexpr auto operator-() & -> mutable_negation_coefficient {
    return {-value};
  }
  constexpr auto operator-() && -> mutable_negation_coefficient {
    return {-value};
  }
};
constexpr auto mutable_negation_input =
    poly::polynomial_t<mutable_negation_coefficient, 1>{
        mutable_negation_coefficient{2}, mutable_negation_coefficient{3}};
static_assert((-mutable_negation_input)[0].value == -2);
static_assert((-mutable_negation_input)[1].value == -3);

struct no_common_scalar {};

using runtime_linear = poly::polynomial_t<double, 1>;
using complex_linear = poly::polynomial_t<std::complex<double>, 1>;
using lane_linear = poly::polynomial_t<polygnition::lanes<double, 4>, 1>;
using static_linear = decltype(poly::literal<1.0, 2.0>());
static_assert(polygnition::ring_ops<polygnition::lanes<double, 4>>);
static_assert(!polygnition::closed_ring<polygnition::lanes<double, 4>>);
static_assert(scalar_addable<runtime_linear, double>);
static_assert(scalar_subtractable<runtime_linear, double>);
static_assert(scalar_multipliable<runtime_linear, double>);
static_assert(scalar_addable<static_linear, double>);
static_assert(scalar_subtractable<static_linear, double>);
static_assert(scalar_multipliable<static_linear, double>);
static_assert(scalar_addable<complex_linear, double>);
static_assert(std::same_as<decltype(std::declval<complex_linear>() +
                                    std::declval<runtime_linear>()),
                           complex_linear>);
static_assert(scalar_addable<lane_linear, double>);
static_assert(std::same_as<decltype(std::declval<lane_linear>() +
                                    std::declval<runtime_linear>()),
                           lane_linear>);
static_assert(!scalar_addable<runtime_linear, no_common_scalar>);
static_assert(!scalar_subtractable<runtime_linear, no_common_scalar>);
static_assert(!scalar_multipliable<runtime_linear, no_common_scalar>);
static_assert(!scalar_addable<static_linear, no_common_scalar>);
static_assert(!scalar_subtractable<static_linear, no_common_scalar>);
static_assert(!scalar_multipliable<static_linear, no_common_scalar>);
static_assert(scalar_addable<poly::polynomial_t<minimal_ring, 1>, minimal_ring>);
static_assert(
    scalar_subtractable<poly::polynomial_t<minimal_ring, 1>, minimal_ring>);
static_assert(
    scalar_multipliable<poly::polynomial_t<minimal_ring, 1>, minimal_ring>);
static_assert(
    polynomial_negatable<poly::polynomial_t<additive_group_coefficient, 1>>);
static_assert(
    polynomial_trimmable<poly::polynomial_t<additive_group_coefficient, 1>>);
static_assert(!polynomial_divisible<
              poly::polynomial_t<polygnition::lanes<double, 4>, 1>,
              poly::polynomial_t<polygnition::lanes<double, 4>, 1>>);
constexpr auto additive_static = poly::static_poly<
    poly::polynomial_t<additive_group_coefficient, 2>{
        additive_group_coefficient{}, additive_group_coefficient{},
        additive_group_coefficient{7}}>{};
static_assert(polynomial_trimmable<decltype(additive_static)>);
static_assert(std::is_same_v<
              decltype(poly::trim(additive_static)),
              poly::static_poly<
                  poly::polynomial_t<additive_group_coefficient, 0>{
                      additive_group_coefficient{7}}>>);

auto check_common_effective_degree_coefficient_types(auto check) -> void {
  check(1.0F);
  check(1.0);
  check(1);
  check(std::int64_t{1});
  check(1U);
  check(std::uint32_t{1});
  check(std::complex<float>{1.0F, -0.5F});
  check(std::complex<double>{1.0, -0.5});
}

constexpr auto compose_static_quartic() {
  constexpr auto x = poly::literal<1.0, 0.0>();
  return (((poly::literal<2.0>() * x + poly::literal<-5.0>()) * x +
           poly::literal<7.0>()) *
              x +
          poly::literal<-11.0>()) *
             x +
         poly::literal<13.0>();
}

template <typename T> auto expect_effective_degree_for(T nonzero) -> void {
  auto const middle = poly::polynomial_t<T, 4>{T{}, T{}, nonzero, T{}, T{}};
  auto const leading = poly::polynomial_t<T, 4>{nonzero, T{}, T{}, T{}, T{}};
  auto const constant = poly::polynomial_t<T, 4>{T{}, T{}, T{}, T{}, nonzero};
  auto const zero = poly::polynomial_t<T, 4>{};

  ut::expect(poly::effective_degree(middle) == 2);
  ut::expect(poly::effective_degree(leading) == 4);
  ut::expect(poly::effective_degree(constant) == 0);
  ut::expect(poly::effective_degree(zero) == -1);
}

template <typename T>
auto expect_effective_degree_for_polynomial_coefficients(T nonzero) -> void {
  using coeff_poly_t = poly::polynomial_t<T, 2>;
  auto const zero_coeff = coeff_poly_t{};
  auto const constant_coeff = coeff_poly_t{T{}, T{}, nonzero};
  auto const linear_coeff = coeff_poly_t{T{}, nonzero, T{}};

  auto const middle = poly::polynomial_t<coeff_poly_t, 4>{
      zero_coeff, zero_coeff, constant_coeff, zero_coeff, zero_coeff};
  auto const leading = poly::polynomial_t<coeff_poly_t, 4>{
      constant_coeff, zero_coeff, zero_coeff, zero_coeff, zero_coeff};
  auto const trailing = poly::polynomial_t<coeff_poly_t, 4>{
      zero_coeff, zero_coeff, zero_coeff, zero_coeff, linear_coeff};
  auto const zero = poly::polynomial_t<coeff_poly_t, 4>{};

  ut::expect(poly::effective_degree(middle) == 2);
  ut::expect(poly::effective_degree(leading) == 4);
  ut::expect(poly::effective_degree(trailing) == 0);
  ut::expect(poly::effective_degree(zero) == -1);
}

template <typename T>
auto expect_effective_degree_for_nested_polynomial_coefficients(T nonzero)
    -> void {
  using leaf_poly_t = poly::polynomial_t<T, 2>;
  using coeff_poly_t = poly::polynomial_t<leaf_poly_t, 2>;

  auto const zero_leaf = leaf_poly_t{};
  auto const constant_leaf = leaf_poly_t{T{}, T{}, nonzero};
  auto const linear_leaf = leaf_poly_t{T{}, nonzero, T{}};
  auto const zero_coeff = coeff_poly_t{};
  auto const constant_coeff = coeff_poly_t{zero_leaf, zero_leaf, constant_leaf};
  auto const linear_coeff = coeff_poly_t{zero_leaf, linear_leaf, zero_leaf};

  auto const middle = poly::polynomial_t<coeff_poly_t, 4>{
      zero_coeff, zero_coeff, constant_coeff, zero_coeff, zero_coeff};
  auto const leading = poly::polynomial_t<coeff_poly_t, 4>{
      constant_coeff, zero_coeff, zero_coeff, zero_coeff, zero_coeff};
  auto const trailing = poly::polynomial_t<coeff_poly_t, 4>{
      zero_coeff, zero_coeff, zero_coeff, zero_coeff, linear_coeff};
  auto const zero = poly::polynomial_t<coeff_poly_t, 4>{};

  ut::expect(poly::effective_degree(middle) == 2);
  ut::expect(poly::effective_degree(leading) == 4);
  ut::expect(poly::effective_degree(trailing) == 0);
  ut::expect(poly::effective_degree(zero) == -1);
}

int main() {
  ut::test("addition_same_degree") = [] {
    // given two degree-2 polynomials
    auto const f = poly::polynomial_t{3., 2., 1.};
    auto const g = poly::polynomial_t{1., 0., 4.};

    // when they are added
    auto const h = f + g;

    // then coefficients are summed by degree
    ut::expect(h == poly::polynomial_t{4., 2., 5.});
  };

  ut::test("arithmetic_expressions_return_polynomial_values") = [] {
    auto const f = poly::polynomial_t{1.0, 2.0, 3.0};
    auto const c = poly::polynomial_t{4.0};
    auto const g = poly::polynomial_t{2.0, 3.0};
    auto const zero = poly::polynomial_t{0.0};

    // Check the expressions themselves: auto intentionally drops references
    // and top-level const when deducing the values in the usage tests below.
    static_assert(std::same_as<decltype(f + c), poly::polynomial_t<double, 2>>);
    static_assert(std::same_as<decltype(g * f), poly::polynomial_t<double, 3>>);
    static_assert(std::same_as<decltype(zero + f), poly::polynomial_t<double, 2>>);
  };

  ut::test("addition_different_degree") = [] {
    // given a degree-2 polynomial and a constant polynomial
    auto const f = poly::polynomial_t{1., 2., 3.};
    auto const c = poly::polynomial_t{4.};

    // when they are added
    auto const h = f + c;

    // then the result keeps the higher degree and adjusts the constant term
    static_assert(
        std::is_same_v<decltype(h), poly::polynomial_t<double, 2> const>);
    ut::expect(h == poly::polynomial_t{1., 2., 7.});
  };

  ut::test("negation_and_subtraction") = [] {
    // given a degree-2 polynomial
    auto const f = poly::polynomial_t{2., -1., 5.};

    // when it is negated and added
    auto const zero = f + (-f);

    // then the result is the zero polynomial
    ut::expect(zero == poly::polynomial_t{0., 0., 0.});
  };

  ut::test("multiplication_degree_adds") = [] {
    // given degree-1 and degree-2 polynomials
    auto const f = poly::polynomial_t{2., 3.};     // 2x + 3
    auto const g = poly::polynomial_t{1., 0., 4.}; // x^2 + 4

    // when they are multiplied
    auto const h = f * g;

    // then the result has degree 3 with correct coefficients
    static_assert(
        std::is_same_v<decltype(h), poly::polynomial_t<double, 3> const>);
    ut::expect(h == poly::polynomial_t{2., 3., 8., 12.});
  };

  ut::test("multiplication_requires_only_closed_ring_operations") = [] {
    auto const f = poly::polynomial_t{minimal_ring{2}, minimal_ring{3}};
    auto const g =
        poly::polynomial_t{minimal_ring{1}, minimal_ring{0}, minimal_ring{4}};

    auto const h = f * g;
    auto const shifted = f + minimal_ring{5};
    auto const scaled = minimal_ring{2} * f;

    ut::expect(h == poly::polynomial_t{minimal_ring{2}, minimal_ring{3},
                                       minimal_ring{8}, minimal_ring{12}});
    ut::expect(shifted == poly::polynomial_t{minimal_ring{2}, minimal_ring{8}});
    ut::expect(scaled == poly::polynomial_t{minimal_ring{4}, minimal_ring{6}});
  };

  ut::test("static_coefficients_survive_algebraic_composition") = [] {
    using composed_t = decltype(compose_static_quartic());
    using expected_t =
        decltype(poly::literal<2.0, -5.0, 7.0, -11.0, 13.0>());

    static_assert(std::is_same_v<composed_t, expected_t>);
    static_assert(std::is_empty_v<composed_t>);
    static_assert(composed_t::value ==
                  poly::polynomial_t{2.0, -5.0, 7.0, -11.0, 13.0});
    static_assert(std::is_same_v<poly::selected_algorithm_t<composed_t, double>,
                                 poly::algorithm::motzkin_t>);
    static_assert(compose_static_quartic() ==
                  poly::literal<2.0, -5.0, 7.0, -11.0, 13.0>());
  };

  ut::test("static_arithmetic_preserves_storage_degree_until_trimmed") = [] {
    auto constexpr sum = poly::literal<1.0, 2.0>() + poly::literal<-1.0, 3.0>();
    auto constexpr zero = poly::literal<1.0, 2.0>() - poly::literal<1.0, 2.0>();

    static_assert(std::is_same_v<decltype(sum),
                                 decltype(poly::literal<0.0, 5.0>()) const>);
    static_assert(std::is_same_v<decltype(zero),
                                 decltype(poly::literal<0.0, 0.0>()) const>);
    static_assert(std::is_same_v<decltype(poly::trim(sum)),
                                 decltype(poly::literal<5.0>())>);
    static_assert(std::is_same_v<decltype(poly::trim(zero)),
                                 decltype(poly::literal<0.0>())>);
    static_assert(poly::trim(sum) == poly::literal<5.0>());
    ut::expect(zero == poly::polynomial_t{0.0, 0.0});
  };

  ut::test("scalar_lifts_to_constant_polynomial") = [] {
    // given a degree-2 polynomial and a scalar
    auto const f = poly::polynomial_t{1., 2., 3.};

    // when adding and multiplying by a scalar
    auto const sum = f + 5.0;
    auto const prod = 2.0 * f;

    // then the scalar acts as a constant polynomial
    ut::expect(sum == poly::polynomial_t{1., 2., 8.});
    ut::expect(prod == poly::polynomial_t{2., 4., 6.});
  };

  ut::test("static_scalar_closure_uses_type_level_constant") = [] {
    auto constexpr sum = poly::literal<1.0, 2.0>() + poly::constant<3.0>;
    auto constexpr left_difference =
        poly::literal<1.0, 2.0>() - poly::constant<3.0>;
    auto constexpr right_difference =
        poly::constant<5.0> - poly::literal<1.0, 2.0>();
    auto constexpr product = poly::constant<2.0> * poly::literal<3.0, 4.0>();

    static_assert(std::is_same_v<decltype(sum),
                                 decltype(poly::literal<1.0, 5.0>()) const>);
    static_assert(
        std::is_same_v<decltype(left_difference),
                       decltype(poly::literal<1.0, -1.0>()) const>);
    static_assert(
        std::is_same_v<decltype(right_difference),
                       decltype(poly::literal<-1.0, 3.0>()) const>);
    static_assert(
        std::is_same_v<decltype(product),
                       decltype(poly::literal<6.0, 8.0>()) const>);
    static_assert(sum == poly::literal<1.0, 5.0>());
    static_assert(left_difference == poly::literal<1.0, -1.0>());
    static_assert(right_difference == poly::literal<-1.0, 3.0>());
    static_assert(product == poly::literal<6.0, 8.0>());
    auto constexpr constant_sum = poly::constant<1.0> + poly::constant<2.0>;
    auto constexpr constant_difference =
        poly::constant<5.0> - poly::constant<2.0>;
    auto constexpr constant_product = poly::constant<2.0> * poly::constant<4.0>;
    auto constexpr constant_negated = -poly::constant<6.0>;
    auto constexpr constant_quotient =
        poly::constant<6.0> / poly::constant<2.0>;

    static_assert(std::is_same_v<decltype(constant_sum),
                                 decltype(poly::literal<3.0>()) const>);
    static_assert(std::is_same_v<decltype(constant_difference),
                                 decltype(poly::literal<3.0>()) const>);
    static_assert(std::is_same_v<decltype(constant_product),
                                 decltype(poly::literal<8.0>()) const>);
    static_assert(std::is_same_v<decltype(constant_negated),
                                 decltype(poly::literal<-6.0>()) const>);
    static_assert(std::is_same_v<decltype(constant_quotient),
                                 decltype(poly::literal<3.0>()) const>);

    auto const literal_product = poly::constant<2> * 3;
    auto const literal_quotient = poly::constant<6.0> / 2;
    static_assert(std::is_same_v<decltype(literal_product),
                                 poly::polynomial_t<int, 0> const>);
    static_assert(std::is_same_v<decltype(literal_quotient),
                                 poly::polynomial_t<double, 0> const>);
    ut::expect(literal_product == poly::polynomial_t{6});
    ut::expect(literal_quotient == poly::polynomial_t{3.0});
  };

  ut::test("runtime_polynomial_accepts_type_level_constant") = [] {
    auto const p = poly::polynomial_t{1.0, 2.0};
    auto const sum = p + poly::constant<3.0>;
    auto const difference = poly::constant<5.0> - p;
    auto const product = poly::constant<2.0> * p;

    static_assert(
        std::is_same_v<decltype(sum), poly::polynomial_t<double, 1> const>);
    ut::expect(sum == poly::polynomial_t{1.0, 5.0});
    ut::expect(difference == poly::polynomial_t{-1.0, 3.0});
    ut::expect(product == poly::polynomial_t{2.0, 4.0});
  };

  ut::test("degree_zero_zero_polynomial_adds_without_normalization") = [] {
    auto const zero = poly::polynomial_t{0.0};
    auto const f = poly::polynomial_t{1.0, 2.0, 3.0};
    auto const h = zero + f;
    static_assert(
        std::is_same_v<decltype(h), poly::polynomial_t<double, 2> const>);
    ut::expect(h == f);
  };

  ut::test("effective_degree_ignores_leading_zero_storage") = [] {
    auto const p = poly::polynomial_t<int, 4>{0, 0, 7, 0, -3};
    auto const zero = poly::polynomial_t{0.0};

    ut::expect(poly::effective_degree(p) == 2);
    ut::expect(poly::effective_degree(zero) == -1);
    static_assert(poly::effective_degree(poly::literal<0.0>()) == -1);
    static_assert(poly::effective_degree(poly::literal<2.0, 0.0, 1.0>()) == 2);
    using static_poly_t = decltype(poly::literal<2.0, 0.0, 1.0>());
    static_assert(poly::effective_degree(static_poly_t{}) == 2);
  };

  ut::test("effective_degree_supports_common_coefficient_types") = [] {
    check_common_effective_degree_coefficient_types([](auto nonzero) {
      expect_effective_degree_for(nonzero);
    });
    expect_effective_degree_for(poly::polynomial_t{0, 0, 1});
    expect_effective_degree_for(poly::polynomial_t{
        std::complex<double>{0.0, 0.0}, std::complex<double>{1.0, -0.5}});

    using coeff_poly_t = poly::polynomial_t<int, 2>;
    static_assert(poly::effective_degree(poly::polynomial_t<coeff_poly_t, 4>{
                      coeff_poly_t{}, coeff_poly_t{}, coeff_poly_t{0, 0, 1},
                      coeff_poly_t{}, coeff_poly_t{}}) == 2);
  };

  ut::test("effective_degree_handles_polynomial_coefficients_with_zero_leading_"
           "terms") = [] {
    check_common_effective_degree_coefficient_types([](auto nonzero) {
      expect_effective_degree_for_polynomial_coefficients(nonzero);
    });

    using coeff_poly_t = poly::polynomial_t<int, 2>;
    static_assert(poly::effective_degree(poly::polynomial_t<coeff_poly_t, 3>{
                      coeff_poly_t{}, coeff_poly_t{0, 0, 2}, coeff_poly_t{},
                      coeff_poly_t{}}) == 2);
  };

  ut::test(
      "effective_degree_handles_polynomial_of_polynomial_coefficients") = [] {
    check_common_effective_degree_coefficient_types([](auto nonzero) {
      expect_effective_degree_for_nested_polynomial_coefficients(nonzero);
    });

    using leaf_poly_t = poly::polynomial_t<int, 2>;
    using coeff_poly_t = poly::polynomial_t<leaf_poly_t, 2>;
    static_assert(
        poly::effective_degree(poly::polynomial_t<coeff_poly_t, 3>{
            coeff_poly_t{},
            coeff_poly_t{leaf_poly_t{}, leaf_poly_t{}, leaf_poly_t{0, 0, 2}},
            coeff_poly_t{}, coeff_poly_t{}}) == 2);
  };

  ut::test("equality_preserves_static_degree") = [] {
    static_assert(poly::same_polynomial(poly::polynomial_t<int, 512>{},
                                        poly::constant<0>));
    auto const zero = poly::polynomial_t{0.0};
    auto const stored_zero = poly::polynomial_t{0.0, 0.0, 0.0};
    auto const p = poly::polynomial_t{0.0, 2.0, -1.0};
    auto const q = poly::polynomial_t{2.0, -1.0};

    ut::expect(stored_zero != zero);
    ut::expect(p != q);
    ut::expect(poly::same_polynomial(stored_zero, zero));
    ut::expect(poly::same_polynomial(p, q));
    ut::expect(!poly::same_polynomial(p, poly::polynomial_t{2.0, 0.0}));
  };

  ut::test("nested_equality_respects_grading") = [] {
    using C = poly::polynomial_t<int, 0>;
    using L = poly::polynomial_t<int, 1>;
    constexpr auto wrap = []<class T>(T x) { return poly::polynomial_t<T, 0>{x}; };
    constexpr auto a = poly::polynomial_t<L, 1>{L{}, L{0, 3}};
    constexpr auto b = wrap(C{3});
    static_assert(a != b && poly::same_polynomial(a, b) && poly::same_polynomial(b, a));
    static_assert(!poly::same_polynomial(wrap(L{1, 3}), b));
    static_assert(poly::same_polynomial(wrap(poly::dual<L>{L{}, L{0, 3}}),
                                        wrap(poly::dual<C>{C{}, C{3}})));
    static_assert(!poly::same_polynomial(wrap(poly::dual<int>{0, 3}),
                                         wrap(poly::taylor_series<int, 2>{0, 0, 3})));
  };

  ut::test("formal_derivative") = [] {
    auto constexpr p = poly::literal<4.0, -3.0, 2.0, -1.0>();
    auto constexpr dp = poly::differentiate(p);
    auto constexpr dc = poly::differentiate(poly::literal<7.0>());

    static_assert(std::is_same_v<decltype(dp),
                                 decltype(poly::literal<12.0, -6.0, 2.0>())
                                     const>);
    static_assert(dp == poly::polynomial_t{12.0, -6.0, 2.0});
    static_assert(dc == poly::polynomial_t{0.0});
    static_assert(poly::effective_degree(dc) == -1);
    static_assert(std::is_same_v<decltype(poly::differentiate(
                                     compose_static_quartic())),
                                 decltype(poly::literal<8.0, -15.0, 14.0,
                                                        -11.0>())>);
  };

  ut::test("scalar_division_preserves_static_degree") = [] {
    auto const p = poly::polynomial_t{6.0, -3.0, 12.0};
    auto const q = p / 3;
    auto constexpr static_q =
        poly::literal<6.0, -3.0, 12.0>() / poly::constant<3.0>;

    static_assert(
        std::is_same_v<decltype(q), poly::polynomial_t<double, 2> const>);
    static_assert(std::is_same_v<decltype(static_q),
                                 decltype(poly::literal<2.0, -1.0, 4.0>())
                                     const>);
    static_assert(!scalar_divisible<poly::polynomial_t<int, 1>, int>);
    ut::expect(q == poly::polynomial_t{2.0, -1.0, 4.0});
    static_assert(static_q == poly::literal<2.0, -1.0, 4.0>());
  };

  ut::test("complex_scalar_division") = [] {
    auto const p = poly::polynomial_t{std::complex<double>{2.0, 4.0},
                                      std::complex<double>{6.0, -2.0}};
    auto const q = p / 2;

    ut::expect(q == poly::polynomial_t{std::complex<double>{1.0, 2.0},
                                       std::complex<double>{3.0, -1.0}});
  };

  ut::test("polynomial_division") = [] {
    auto const u = poly::polynomial_t{2.0, 5.0, 3.0, 4.0};
    auto const f = poly::polynomial_t{1.0, 2.0, 1.0};
    auto const [q, r] = poly::divide(u, f);

    static_assert(poly::field_coefficient<double>);
    static_assert(poly::field_coefficient<std::complex<double>>);
    static_assert(!poly::field_coefficient<int>);
    static_assert(!polynomial_divisible<poly::polynomial_t<int, 1>,
                                        poly::polynomial_t<int, 0>>);
    ut::expect(q == poly::polynomial_t{2.0, 1.0});
    ut::expect(r == poly::polynomial_t{-1.0, 3.0});
    ut::expect(poly::same_polynomial((q * f) + r, u));
    ut::expect(poly::effective_degree(r) < poly::effective_degree(f));
  };

  ut::test("monic_division_over_rings") = [] {
    constexpr auto u = poly::literal<2, 5, 3, 4>();
    constexpr auto f = poly::literal<1, 2, 1>();
    constexpr auto qr = poly::divide_monic(u, f);
    static_assert(qr.first == poly::literal<2, 1>());
    static_assert(qr.second == poly::literal<-1, 3>());
    static_assert(poly::same_polynomial(qr.first * f + qr.second, u));
    static_assert(std::is_empty_v<decltype(qr.first)>);

    // Truncated series coefficients have no field division. Their
    // multiplicative identity must be lifted into the constant slot, respecting
    // the grading.
    using coefficient = poly::dual<int>;
    auto const ring_u =
        poly::polynomial_t{coefficient{2, 0}, coefficient{5, 1},
                           coefficient{3, 2}, coefficient{4, 3}};
    auto const ring_f = poly::polynomial_t{coefficient{0, 1}, coefficient{0, 2},
                                           coefficient{0, 1}};
    auto const [q, r] = poly::divide_monic(ring_u, ring_f);
    static_assert(polygnition::closed_ring<coefficient>);
    static_assert(!poly::field_coefficient<coefficient>);
    ut::expect(poly::same_polynomial(q * ring_f + r, ring_u));

    // Unsigned arithmetic supplies a ring with zero divisors (modulo 2^32).
    for (std::uint32_t a = 0; a < 32; ++a) {
      auto const numerator = poly::polynomial_t{a, 7U - a, a * a, 4U};
      auto const divisor = poly::polynomial_t{1U, a, 2U};
      auto const [mq, mr] = poly::divide_monic(numerator, divisor);
      ut::expect(poly::same_polynomial(mq * divisor + mr, numerator));
      ut::expect(poly::effective_degree(mr) < poly::effective_degree(divisor));
    }
  };

  ut::test("monic_division_identity_and_degree_boundaries") = [] {
    constexpr auto u = poly::literal<2, 3>();
    constexpr auto identity = poly::divide_monic(u, poly::literal<1>());
    static_assert(identity.first == u);
    static_assert(identity.second == poly::literal<0>());
    constexpr auto larger = poly::divide_monic(u, poly::literal<1, 2, 3>());
    static_assert(larger.first == poly::literal<0>());
    static_assert(larger.second == u);
    constexpr auto zero =
        poly::divide_monic(poly::literal<0>(), poly::literal<1, 2>());
    static_assert(zero.first == poly::literal<0>());
    static_assert(zero.second == poly::literal<0>());
  };

  ut::test("monic_division_rejects_nonmonic_divisors") = [] {
    for (auto leading : {0, 2, -1}) {
      ut::expect(ut::throws<std::invalid_argument>([&] {
        (void)poly::divide_monic(poly::polynomial_t{2, 3, 4},
                                 poly::polynomial_t{leading, 1});
      }));
    }
  };

  ut::test("polynomial_division_by_constant") = [] {
    auto constexpr u = poly::polynomial_t{2.0, 5.0, 3.0, 4.0};
    auto constexpr f = poly::polynomial_t{2.0};
    auto constexpr division = poly::divide(u, f);
    auto constexpr expected = std::pair{poly::polynomial_t{1.0, 2.5, 1.5, 2.0},
                                        poly::polynomial_t{0.0}};
    auto constexpr static_division =
        poly::divide(poly::literal<2.0, 5.0, 3.0, 4.0>(),
                     poly::literal<2.0>());

    static_assert(division == expected);
    static_assert(std::is_same_v<
                  decltype(static_division.first),
                  decltype(poly::literal<1.0, 2.5, 1.5, 2.0>())>);
    static_assert(static_division.first ==
                  poly::literal<1.0, 2.5, 1.5, 2.0>());
    static_assert(static_division.second == poly::literal<0.0>());
  };

  ut::test("polynomial_division_by_larger_degree") = [] {
    auto const u = poly::polynomial_t{2.0, 3.0};
    auto const f = poly::polynomial_t{1.0, -1.0, 4.0};
    auto const [q, r] = poly::divide(u, f);

    ut::expect(q == poly::polynomial_t{0.0});
    ut::expect(r == u);
    ut::expect(poly::same_polynomial((q * f) + r, u));
  };

  ut::test("polynomial_division_rejects_zero_leading_divisor") = [] {
    auto const u = poly::polynomial_t{2.0, 5.0, 3.0, 4.0};
    auto const zero_constant = poly::polynomial_t{0.0};
    auto const leading_zero = poly::polynomial_t{0.0, 1.0, -1.0};
    auto zero_constant_threw = false;
    auto leading_zero_threw = false;

    try {
      (void)poly::divide(u, zero_constant);
    } catch (std::invalid_argument const &) {
      zero_constant_threw = true;
    }
    try {
      (void)poly::divide(u, leading_zero);
    } catch (std::invalid_argument const &) {
      leading_zero_threw = true;
    }

    ut::expect(zero_constant_threw);
    ut::expect(leading_zero_threw);
  };
  ut::test("monic_reduction_can_discard_the_quotient") = [] {
    auto const p = poly::polynomial_t{1, 2, 3, 4, 5};
    ut::expect(poly::remainder_monic(p, poly::literal<1, 0, -4>()) ==
               poly::literal<12, 33>());
    ut::expect(ut::throws<std::invalid_argument>(
        [&] { (void)poly::remainder_monic(p, poly::literal<2, 0, 1>()); }));
  };
}
