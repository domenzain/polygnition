#include <polygnition/geometric_sum.hpp>

#include <boost/ut.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <limits>
#include <polygnition/taylor.hpp>
#include <type_traits>

namespace poly = polygnition::polynomial;
namespace ut = boost::ut;

namespace {

template <int Terms>
[[nodiscard]] constexpr auto direct_real_sum(long double x) -> long double {
  auto sum = 0.0L;
  auto power = 1.0L;
  for (auto i = 0; i < Terms; ++i) {
    sum += power;
    power *= x;
  }
  return sum;
}

template <int Terms>
[[nodiscard]] constexpr auto direct_complex_sum(std::complex<long double> x)
    -> std::complex<long double> {
  auto sum = std::complex<long double>{};
  auto power = std::complex<long double>{1.0L, 0.0L};
  for (auto i = 0; i < Terms; ++i) {
    sum += power;
    power *= x;
  }
  return sum;
}

auto expect_real_close(double got, long double expected,
                       long double relative_tolerance = 8.0e-15L) -> void {
  auto const error = std::abs(static_cast<long double>(got) - expected);
  auto const scale = std::max(1.0L, std::abs(expected));
  ut::expect(error <= relative_tolerance * scale);
}

auto expect_complex_close(std::complex<double> got,
                          std::complex<long double> expected,
                          long double relative_tolerance = 2.0e-14L) -> void {
  auto const error =
      std::abs(std::complex<long double>{got.real(), got.imag()} - expected);
  auto const scale = std::max(1.0L, std::abs(expected));
  ut::expect(error <= relative_tolerance * scale);
}

struct minimal_ring {
  int value{};

  constexpr minimal_ring() = default;
  constexpr explicit(false) minimal_ring(int value) : value(value) {}

  friend constexpr auto operator+(minimal_ring lhs, minimal_ring rhs)
      -> minimal_ring {
    return lhs.value + rhs.value;
  }

  friend constexpr auto operator*(minimal_ring lhs, minimal_ring rhs)
      -> minimal_ring {
    return lhs.value * rhs.value;
  }
};

constexpr auto make_dual(double derivative, double value)
    -> poly::dual<double> {
  auto result = poly::dual<double>{};
  result[0] = derivative;
  result[1] = value;
  return result;
}

constexpr auto make_order_two(double second, double first, double value)
    -> poly::taylor_series<double, 2> {
  auto result = poly::taylor_series<double, 2>{};
  result[0] = second;
  result[1] = first;
  result[2] = value;
  return result;
}

static_assert(poly::geometric_sum<0>(2.0) == 0.0);
static_assert(poly::geometric_sum<1>(2.0) == 1.0);
static_assert(poly::geometric_sum<4>(2.0) == 15.0);
static_assert(poly::geometric_sum<1>(std::numeric_limits<double>::max()) ==
              1.0);
static_assert(poly::geometric_sum<2>(std::numeric_limits<double>::max()) ==
              std::numeric_limits<double>::max());
static_assert(poly::geometric_sum<3>(1e154) == 1e308);
static_assert(poly::geometric_sum<4>(minimal_ring{2}).value == 15);

constexpr auto constexpr_dual = poly::geometric_sum<4>(make_dual(1.0, 1.0));
static_assert(constexpr_dual[1] == 4.0);
static_assert(constexpr_dual[0] == 6.0);

constexpr auto constexpr_variable = poly::literal<1.0, 0.0>();
constexpr auto constexpr_polynomial_sum =
    poly::geometric_sum<4>(constexpr_variable);
static_assert(
    std::same_as<std::remove_cvref_t<decltype(constexpr_polynomial_sum)>,
                 decltype(poly::literal<1.0, 1.0, 1.0, 1.0>())>);
static_assert(constexpr_polynomial_sum == poly::literal<1.0, 1.0, 1.0, 1.0>());
static_assert(std::same_as<std::remove_cvref_t<decltype(poly::geometric_sum<0>(
                               constexpr_variable))>,
                           decltype(poly::literal<0.0>())>);
static_assert(std::same_as<std::remove_cvref_t<decltype(poly::geometric_sum<1>(
                               constexpr_variable))>,
                           decltype(poly::literal<1.0>())>);

} // namespace

int main() {
  ut::test("scalar_sum_matches_independent_power_reference") = [] {
    for (auto const x :
         std::array{0.0, -1.0, 1.0, 1.0 + 1.0e-12, 0.25, -0.75}) {
      expect_real_close(poly::geometric_sum<64>(x),
                        direct_real_sum<64>(static_cast<long double>(x)));
    }
  };

  ut::test("scalar_sum_handles_large_finite_inputs_without_final_square") = [] {
    auto constexpr largest = std::numeric_limits<double>::max();
    for (auto const x : std::array{largest, -largest, 1.0e100, -1.0e100}) {
      auto const one_term = poly::geometric_sum<1>(x);
      auto const two_terms = poly::geometric_sum<2>(x);

      ut::expect(std::isfinite(one_term));
      ut::expect(one_term == 1.0);
      ut::expect(std::isfinite(two_terms));
      expect_real_close(two_terms,
                        direct_real_sum<2>(static_cast<long double>(x)));
    }
  };

  ut::test("zero_and_one_term_are_constexpr_identities") = [] {
    auto constexpr x = 3.5;
    static_assert(poly::geometric_sum<0>(x) == 0.0);
    static_assert(poly::geometric_sum<1>(x) == 1.0);

    auto constexpr x_dual = make_dual(2.0, 3.0);
    auto constexpr zero = poly::geometric_sum<0>(x_dual);
    auto constexpr one = poly::geometric_sum<1>(x_dual);
    static_assert(zero == make_dual(0.0, 0.0));
    static_assert(one == make_dual(0.0, 1.0));
    ut::expect(zero == make_dual(0.0, 0.0));
    ut::expect(one == make_dual(0.0, 1.0));
  };

  ut::test("complex_sum_matches_independent_power_reference") = [] {
    for (auto const z :
         std::array{std::complex<double>{0.25, -0.75},
                    std::complex<double>{-0.5, 0.125},
                    std::complex<double>{0.875, 0.375},
                    std::complex<double>{1.0 + 1.0e-12, -1.0e-12}}) {
      auto const expected =
          direct_complex_sum<17>({static_cast<long double>(z.real()),
                                  static_cast<long double>(z.imag())});
      expect_complex_close(poly::geometric_sum<17>(z), expected);
    }
  };

  ut::test("taylor_sum_preserves_truncation_and_derivatives") = [] {
    auto const dual = poly::geometric_sum<4>(make_dual(1.0, 1.0));
    ut::expect(dual[1] == 4.0);
    ut::expect(dual[0] == 6.0);
    ut::expect(dual.derivative<0>() == 4.0);
    ut::expect(dual.derivative<1>() == 6.0);

    // x = 1 + ε, stored as [a₂, a₁, value].
    auto const order_two =
        poly::geometric_sum<4>(make_order_two(0.0, 1.0, 1.0));
    ut::expect(order_two[2] == 4.0);
    ut::expect(order_two[1] == 6.0);
    ut::expect(order_two[0] == 4.0);
    ut::expect(order_two.derivative<1>() == 6.0);
    ut::expect(order_two.derivative<2>() == 8.0);
  };

  ut::test("ordinary_polynomial_sum_grows_its_compile_time_degree") = [] {
    auto const x = poly::polynomial_t<double, 1>{1.0, 0.0};
    auto const got = poly::geometric_sum<4>(x);
    static_assert(std::same_as<std::remove_cvref_t<decltype(got)>,
                               poly::polynomial_t<double, 3>>);
    ut::expect(got == poly::polynomial_t<double, 3>{1.0, 1.0, 1.0, 1.0});
  };

  ut::test("lanes_compute_each_geometric_sum_independently") = [] {
    using lane_type = polygnition::lanes<double, 4>;
    auto constexpr inputs = std::array{0.0, 0.25, -0.5, 2.0};
    auto const x = lane_type::load(inputs.data());
    auto const got = poly::geometric_sum<8>(x);

    for (auto i = std::size_t{}; i < inputs.size(); ++i) {
      expect_real_close(
          got[i], direct_real_sum<8>(static_cast<long double>(inputs[i])));
    }
  };
}
