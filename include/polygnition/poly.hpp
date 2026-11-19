#pragma once
#include "polygnition/util.hpp"
#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <ranges>
#include <tuple>
#include <type_traits>
#include <utility>

namespace polygnition::polynomial {
namespace algorithm {
struct horner_t {};
} // namespace algorithm

inline constexpr algorithm::horner_t horner{};

template <typename T> struct polynomial_subject_traits;
template <typename T>
using polynomial_subject_traits_t = polynomial_subject_traits<std::remove_cvref_t<T>>;

namespace detail {
[[nodiscard]] constexpr auto coefficient_storage_index(
    int polynomial_degree, int coefficient_degree) noexcept -> std::size_t {
  return static_cast<std::size_t>(polynomial_degree - coefficient_degree);
}
} // namespace detail

struct evaluate_t {
  template <typename P, typename... Vars>
    requires requires(evaluate_t const &self, P const &p, Vars &&...vars) {
      polygnition::tag_invoke(self, horner, p,
                              std::forward<Vars>(vars)...);
    }
  [[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
  operator()(P const &p, Vars &&...vars) const {
    return polygnition::tag_invoke(*this, horner, p,
                                   std::forward<Vars>(vars)...);
  }

  template <typename Algorithm, typename P, typename... Vars>
    requires requires(evaluate_t const &self, Algorithm algorithm, P const &p,
                      Vars &&...vars) {
      polygnition::tag_invoke(self, algorithm, p, std::forward<Vars>(vars)...);
    }
  [[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
  operator()(Algorithm algorithm, P const &p, Vars &&...vars) const {
    return polygnition::tag_invoke(*this, algorithm, p,
                                   std::forward<Vars>(vars)...);
  }
};

inline constexpr evaluate_t evaluate{};

template <typename Algorithm, typename Subject, typename... Vars>
concept evaluatable = requires(Algorithm algorithm, Subject const &subject,
                               Vars &&...vars) {
  evaluate(algorithm, subject, std::forward<Vars>(vars)...);
};

template <typename Subject, typename... Vars>
concept automatically_evaluatable = requires(Subject const &subject,
                                             Vars &&...vars) {
  evaluate(subject, std::forward<Vars>(vars)...);
};

// A distinct empty base per tag preserves dense layout for nested polynomials.
template <typename Tag> struct evaluatable_interface {
  template <typename Self, typename... Vars>
    requires automatically_evaluatable<Self, Vars...>
  [[nodiscard]] constexpr auto operator()(this Self const &self, Vars const &...x) {
    return evaluate(self, x...);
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

namespace detail {

template <typename Coefficient, int Degree>
struct polynomial_subject_defaults {
  using coefficient_type = Coefficient;

  static constexpr int degree = Degree;

};

} // namespace detail

using detail::polynomial_subject_defaults;

template <typename T, int N>
struct polynomial_subject_traits<polynomial_t<T, N>>
    : polynomial_subject_defaults<T, N> {};

template <polynomial_t P>
struct polynomial_subject_traits<static_poly<P>>
    : polynomial_subject_defaults<typename static_poly<P>::value_type,
                                  static_poly<P>::degree> {
  [[nodiscard]] static consteval auto static_polynomial() { return P; }
};

namespace detail {
template <typename T>
using polynomial_subject_traits = ::polygnition::polynomial::polynomial_subject_traits<T>;

template <typename T>
using polynomial_subject_traits_t = ::polygnition::polynomial::polynomial_subject_traits_t<T>;

template <typename T>
concept polynomial_subject = requires {
  typename polynomial_subject_traits_t<T>::coefficient_type;
  { polynomial_subject_traits_t<T>::degree } ->
      std::convertible_to<int>;
};

template <typename T>
concept coefficient_polynomial_subject =
    polynomial_subject<T> &&
    polynomial_subject_traits_t<T>::degree >= 0 &&
    std::ranges::random_access_range<std::remove_cvref_t<T> const> &&
    std::ranges::sized_range<std::remove_cvref_t<T> const> &&
    std::same_as<
        std::ranges::range_value_t<std::remove_cvref_t<T> const>,
        typename polynomial_subject_traits_t<T>::coefficient_type> &&
    std::same_as<std::remove_cvref_t<std::ranges::range_reference_t<
                     std::remove_cvref_t<T> const>>,
                 typename polynomial_subject_traits_t<T>::coefficient_type> &&
    requires(std::remove_cvref_t<T> const &p, std::size_t storage_index,
             int coefficient_degree) {
      p[storage_index];
      p.coeff(coefficient_degree);
      requires std::same_as<
          std::remove_cvref_t<decltype(p[storage_index])>,
          typename polynomial_subject_traits_t<T>::coefficient_type>;
      requires std::same_as<
          std::remove_cvref_t<decltype(p.coeff(coefficient_degree))>,
          typename polynomial_subject_traits_t<T>::coefficient_type>;
    };

} // namespace detail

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

template <typename P, typename X>
  requires detail::coefficient_polynomial_subject<P> && requires(typename polynomial_subject_traits_t<P>::coefficient_type c, X x,
        std::common_type_t<typename polynomial_subject_traits_t<P>::coefficient_type, X> value) { value = polygnition::fma(value, x, c); }
[[nodiscard]] constexpr auto tag_invoke(evaluate_t, algorithm::horner_t, P const &p, X const &x) {
  using result_type = std::common_type_t<typename polynomial_subject_traits_t<P>::coefficient_type, X>;
  // Seeded Horner, TAOCP vol. 2, §4.6.4, eq. (2) (p. 486).
  auto value = static_cast<result_type>(p[0]);
  for (std::size_t i = 1; i < std::ranges::size(p); ++i)
    value = polygnition::fma(value, x, p[i]);
  return value;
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
