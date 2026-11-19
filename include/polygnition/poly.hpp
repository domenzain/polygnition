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

template <typename Tag> struct evaluatable_interface {
  template <typename Self, typename X>
    requires requires(typename Self::value_type coefficient, X x, std::common_type_t<typename Self::value_type, X> value) {
      value = value * x + coefficient;
    }
  [[nodiscard]] constexpr auto operator()(this Self const &self, X const &x) {
    using result_type = std::common_type_t<typename Self::value_type, X>;
    // Seeded Horner, TAOCP vol. 2, §4.6.4, eq. (2) (p. 486).
    auto value = static_cast<result_type>(self[0]);
    for (std::size_t i = 1; i < self.size(); ++i) {
      value = value * x + self[i];
    }
    return value;
  }
};

// cₙxⁿ + cₙ₋₁xⁿ⁻¹ + … + c₀x⁰, stored as [cₙ, …, c₀].
template <typename T, int N>
  requires(N >= 0)
struct polynomial_t : std::array<T, static_cast<std::size_t>(N + 1)>,
                      evaluatable_interface<polynomial_t<T, N>> {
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

template <polynomial_t P>
struct static_poly : evaluatable_interface<static_poly<P>> {
  using polynomial_type = std::remove_cvref_t<decltype(P)>;
  using value_type = typename polynomial_type::value_type;
  static constexpr int degree = polynomial_type::degree;
  static inline constexpr polynomial_type value = P;

  template <int Degree>
  [[nodiscard]] constexpr auto coeff() const noexcept -> value_type {
    return value.template coeff<Degree>();
  }

  [[nodiscard]] constexpr auto coeff(int const degree_index) const noexcept
      -> value_type {
    return value.coeff(degree_index);
  }

  [[nodiscard]] constexpr auto operator[](std::size_t i) const noexcept
      -> value_type {
    return value[i];
  }

  [[nodiscard]] static constexpr auto size() noexcept -> std::size_t {
    return static_cast<std::size_t>(degree + 1);
  }

  [[nodiscard]] static constexpr auto empty() noexcept -> bool { return false; }

  [[nodiscard]] constexpr auto begin() const noexcept { return value.begin(); }
  [[nodiscard]] constexpr auto end() const noexcept { return value.end(); }
  [[nodiscard]] constexpr auto cbegin() const noexcept { return value.cbegin(); }
  [[nodiscard]] constexpr auto cend() const noexcept { return value.cend(); }
};

template <typename T, int N>
[[nodiscard]] constexpr auto degree(polynomial_t<T, N> const &) noexcept -> int {
  return N;
}

template <polynomial_t P>
[[nodiscard]] constexpr auto degree(static_poly<P> const &) noexcept -> int {
  return static_poly<P>::degree;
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

template <std::size_t I, polynomial_t P>
[[nodiscard]] constexpr auto get(static_poly<P>) noexcept
    -> typename static_poly<P>::value_type {
  static_assert(I < static_poly<P>::size(),
                "coefficient index exceeds polynomial storage");
  return static_poly<P>::value[I];
}

// NOTE: polynomial_t{cₙ, …, c₀}; deduction guide
template <class T, class... U>
polynomial_t(T, U...) -> polynomial_t<std::common_type_t<T, U...>, sizeof...(U)>;

template <auto... Cs>
  requires(sizeof...(Cs) > 0)
[[nodiscard]] consteval auto literal() {
  using value_type = std::common_type_t<decltype(Cs)...>;
  return static_poly<polynomial_t<value_type, sizeof...(Cs) - 1>{
      static_cast<value_type>(Cs)...}>{};
}
} // namespace polygnition::polynomial

namespace std {

template <typename T, int N>
struct tuple_size<::polygnition::polynomial::polynomial_t<T, N>>
    : integral_constant<size_t, N + 1> {};

template <size_t I, typename T, int N>
struct tuple_element<I, ::polygnition::polynomial::polynomial_t<T, N>> {
  using type = T;
};

template <::polygnition::polynomial::polynomial_t P>
struct tuple_size<::polygnition::polynomial::static_poly<P>>
    : integral_constant<
          size_t,
          static_cast<size_t>(
              ::polygnition::polynomial::static_poly<P>::degree + 1)> {};

template <size_t I, ::polygnition::polynomial::polynomial_t P>
struct tuple_element<I, ::polygnition::polynomial::static_poly<P>> {
  using type = typename ::polygnition::polynomial::static_poly<P>::value_type;
};
} // namespace std
