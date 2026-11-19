#pragma once
#include <array>
#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

namespace polygnition::polynomial {

namespace detail {
[[nodiscard]] constexpr auto coefficient_storage_index(
    int polynomial_degree, int coefficient_degree) noexcept -> std::size_t {
  return static_cast<std::size_t>(polynomial_degree - coefficient_degree);
}
} // namespace detail

// cₙxⁿ + cₙ₋₁xⁿ⁻¹ + … + c₀x⁰, stored as [cₙ, …, c₀].
template <typename T, int N>
  requires(N >= 0)
struct polynomial_t : std::array<T, static_cast<std::size_t>(N + 1)> {
  using value_type = T;
  static constexpr int degree = N;

  template <int Degree>
  [[nodiscard]] constexpr auto coeff() noexcept -> T & {
    static_assert(Degree >= 0, "coefficient degree must be non-negative");
    static_assert(Degree <= N, "coefficient degree exceeds polynomial degree");
    return (*this)[detail::coefficient_storage_index(N, Degree)];
  }

  template <int Degree>
  [[nodiscard]] constexpr auto coeff() const noexcept -> T {
    static_assert(Degree >= 0, "coefficient degree must be non-negative");
    static_assert(Degree <= N, "coefficient degree exceeds polynomial degree");
    return (*this)[detail::coefficient_storage_index(N, Degree)];
  }

  [[nodiscard]] constexpr auto coeff(int const degree_index) const noexcept -> T {
    if (degree_index < 0 || degree_index > N) {
      return T{};
    }
    return (*this)[detail::coefficient_storage_index(N, degree_index)];
  }

  template <typename X>
    requires requires(T coefficient, X x, std::common_type_t<T, X> value) {
      value = value * x + coefficient;
    }
  [[nodiscard]] constexpr auto operator()(X const &x) const {
    using result_type = std::common_type_t<T, X>;
    // Seeded Horner, TAOCP vol. 2, §4.6.4, eq. (2) (p. 486).
    auto value = static_cast<result_type>((*this)[0]);
    for (std::size_t i = 1; i < this->size(); ++i) {
      value = value * x + (*this)[i];
    }
    return value;
  }
};

template <typename T, int N>
[[nodiscard]] constexpr auto degree(polynomial_t<T, N> const &) noexcept -> int {
  return N;
}

template <std::size_t I, typename T, int N>
[[nodiscard]] constexpr decltype(auto) get(polynomial_t<T, N> &p) noexcept {
  static_assert(I < static_cast<std::size_t>(N + 1),
                "coefficient index exceeds polynomial storage");
  return (p[I]);
}

template <std::size_t I, typename T, int N>
[[nodiscard]] constexpr decltype(auto) get(polynomial_t<T, N> const &p) noexcept {
  static_assert(I < static_cast<std::size_t>(N + 1),
                "coefficient index exceeds polynomial storage");
  return (p[I]);
}

template <std::size_t I, typename T, int N>
[[nodiscard]] constexpr decltype(auto) get(polynomial_t<T, N> &&p) noexcept {
  static_assert(I < static_cast<std::size_t>(N + 1),
                "coefficient index exceeds polynomial storage");
  return std::move(p[I]);
}

template <std::size_t I, typename T, int N>
[[nodiscard]] constexpr decltype(auto) get(polynomial_t<T, N> const &&p) noexcept {
  static_assert(I < static_cast<std::size_t>(N + 1),
                "coefficient index exceeds polynomial storage");
  return std::move(p[I]);
}

// NOTE: polynomial_t{cₙ, …, c₀}; deduction guide
template <class T, class... U>
polynomial_t(T, U...) -> polynomial_t<std::common_type_t<T, U...>, sizeof...(U)>;
} // namespace polygnition::polynomial

namespace std {

template <typename T, int N>
struct tuple_size<::polygnition::polynomial::polynomial_t<T, N>>
    : integral_constant<size_t, N + 1> {};

template <size_t I, typename T, int N>
struct tuple_element<I, ::polygnition::polynomial::polynomial_t<T, N>> {
  using type = T;
};
} // namespace std
