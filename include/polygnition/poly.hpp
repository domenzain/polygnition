#pragma once
#include <array>
#include <cstddef>
#include <type_traits>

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
};

template <typename T, int N>
[[nodiscard]] constexpr auto degree(polynomial_t<T, N> const &) noexcept -> int {
  return N;
}

// NOTE: polynomial_t{cₙ, …, c₀}; deduction guide
template <class T, class... U>
polynomial_t(T, U...) -> polynomial_t<std::common_type_t<T, U...>, sizeof...(U)>;
} // namespace polygnition::polynomial
