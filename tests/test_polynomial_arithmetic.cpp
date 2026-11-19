#include <boost/ut.hpp>
#include <complex>
#include <concepts>
#include <cstdint>
#include <polygnition/poly.hpp>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace poly = polygnition::polynomial;
namespace ut = boost::ut;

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
                                        poly::literal<0>()));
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
  };
}
