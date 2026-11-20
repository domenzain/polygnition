#pragma once
#include "polygnition/structured.hpp"
#include <limits>

namespace polygnition::polynomial {

// TAOCP vol. 2, §4.6.3, ex. 26 (answer p. 695).
// Elements retain only powers below degree(Modulus). The modulus is part of
// the type, so arithmetic cannot accidentally combine different relations.
template <polynomial_t Modulus>
  requires(
      Modulus.degree > 0 &&
      Modulus[0] ==
          detail::lift_coefficient<typename decltype(Modulus)::value_type>(1))
class polynomial_residue {
  using T = typename decltype(Modulus)::value_type;
  static constexpr int degree = Modulus.degree;
  using representative = polynomial_t<T, degree - 1>;
  representative value_{};

  // Unsigned coefficients must also wrap in intermediate products. The usual
  // integer promotions would multiply unsigned shorts as signed ints.
  using work_type = std::conditional_t<
      std::unsigned_integral<T> && sizeof(T) < sizeof(unsigned), unsigned, T>;
  template <typename R, typename S, int D>
  static constexpr auto coefficients_as(polynomial_t<S, D> const &p) {
    if constexpr (std::same_as<R, S>)
      return p;
    else {
      polynomial_t<R, D> out{};
      std::ranges::transform(p, out.begin(),
                             [](S x) { return static_cast<R>(x); });
      return out;
    }
  }
  template <typename S>
  constexpr explicit polynomial_residue(
      polynomial_t<S, degree - 1> const &value)
      : value_(coefficients_as<T>(value)) {}
  static constexpr bool binomial = [] {
    // The binomial shortcut needs -Modulus.back() in its coefficient domain.
    if constexpr (std::signed_integral<T>)
      if (Modulus.back() == std::numeric_limits<T>::min())
        return false;
    for (int i = 1; i < degree; ++i)
      if (Modulus[i] != T{})
        return false;
    return true;
  }();

public:
  constexpr polynomial_residue() = default;
  template <typename Scalar>
    requires std::convertible_to<Scalar, T> &&
             (std::same_as<std::common_type_t<T, Scalar>, T> ||
              (std::integral<T> && std::integral<Scalar>))
  constexpr polynomial_residue(Scalar scalar) {
    value_.back() = static_cast<T>(scalar);
  }

  [[nodiscard]] static constexpr auto generator() {
    polynomial_residue x;
    if constexpr (degree == 1) {
      if constexpr (std::signed_integral<T> &&
                    Modulus.back() == std::numeric_limits<T>::min())
        throw std::overflow_error("residue generator is unrepresentable");
      else
        x.value_.back() = -Modulus.back();
    } else
      x.value_.template coeff<1>() = detail::lift_coefficient<T>(1);
    return x;
  }

  [[nodiscard]] constexpr T coeff(int exponent) const {
    return value_.coeff(exponent);
  }
  friend constexpr bool operator==(polynomial_residue const &,
                                   polynomial_residue const &) = default;
  friend constexpr auto operator+(polynomial_residue a, polynomial_residue b) {
    return polynomial_residue(a.value_ + b.value_);
  }
  friend constexpr auto operator-(polynomial_residue a, polynomial_residue b) {
    return polynomial_residue(a.value_ - b.value_);
  }
  friend constexpr auto operator-(polynomial_residue a) {
    return polynomial_residue(-a.value_);
  }
  friend constexpr auto operator*(polynomial_residue a, polynomial_residue b) {
    auto const product = coefficients_as<work_type>(a.value_) *
                         coefficients_as<work_type>(b.value_);
    constexpr auto modulus = coefficients_as<work_type>(Modulus);
    if constexpr (binomial)
      return polynomial_residue(
          remainder_binomial<degree>(product, -modulus.back()));
    else
      return polynomial_residue(remainder_monic(product, modulus));
  }
};

template <polynomial_t Modulus>
  requires requires { typename polynomial_residue<Modulus>; }
[[nodiscard]] constexpr auto modulo(static_poly<Modulus>) {
  return polynomial_residue<Modulus>::generator();
}

template <polynomial_t Modulus, std::integral Integer>
[[nodiscard]] constexpr auto power(polynomial_residue<Modulus> base,
                                   Integer n) {
  if constexpr (std::signed_integral<Integer>)
    if (n < 0)
      throw std::domain_error("negative residue exponent");
  // TAOCP 4.6.3, Algorithm A. Direct products let Clang keep accumulator
  // coefficients in separate registers across iterations of a residue jump.
  polynomial_residue<Modulus> result{1};
  while (n != 0) {
    if (n % 2)
      result = result * base;
    n /= 2;
    if (n != 0)
      base = base * base;
  }
  return result;
}

} // namespace polygnition::polynomial
