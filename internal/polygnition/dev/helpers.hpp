#pragma once
#include <array>
#include <cstddef>
#include <polygnition/poly.hpp>
#include <utility>

namespace polygnition::dev {

namespace poly = polygnition::polynomial;

// constexpr iota array: {start + step*0, start + step*1, ...}
template <typename T, std::size_t K, std::size_t... I>
constexpr auto iota_array_impl(T start, T step,
                               std::index_sequence<I...>) noexcept {
  return std::array<T, K>{static_cast<T>(start + step * static_cast<T>(I))...};
}

template <typename T, std::size_t K>
constexpr auto iota_array(T start = T{1}, T step = T{1}) noexcept {
  return iota_array_impl<T, K>(start, step, std::make_index_sequence<K>{});
}

// iota coefficients {c_n..c_0}: {start, ..., start + step * N}
template <typename T = double, int N>
constexpr auto iota_poly(T start = T{1}, T step = T{1}) noexcept {
  auto const a = iota_array<T, static_cast<std::size_t>(N + 1)>(start, step);
  return poly::polynomial_t<T, N>{a};
}


struct counted_scalar {
  int value{};
  inline static int additions = 0;
  inline static int multiplications = 0;

  counted_scalar() = default;
  counted_scalar(int v) : value(v) {}

  friend auto operator==(counted_scalar, counted_scalar) -> bool = default;

  friend auto operator+(counted_scalar lhs, counted_scalar rhs)
      -> counted_scalar {
    ++additions;
    return counted_scalar{lhs.value + rhs.value};
  }

  friend auto operator-(counted_scalar lhs, counted_scalar rhs)
      -> counted_scalar {
    return counted_scalar{lhs.value - rhs.value};
  }

  friend auto operator-(counted_scalar value) -> counted_scalar {
    return counted_scalar{-value.value};
  }

  friend auto operator*(counted_scalar lhs, counted_scalar rhs)
      -> counted_scalar {
    ++multiplications;
    return counted_scalar{lhs.value * rhs.value};
  }

  friend auto operator+=(counted_scalar &lhs, counted_scalar rhs)
      -> counted_scalar & {
    lhs = lhs + rhs;
    return lhs;
  }

  friend auto operator-=(counted_scalar &lhs, counted_scalar rhs)
      -> counted_scalar & {
    lhs = lhs - rhs;
    return lhs;
  }

  friend auto operator*=(counted_scalar &lhs, counted_scalar rhs)
      -> counted_scalar & {
    lhs = lhs * rhs;
    return lhs;
  }

  static void reset_counts() {
    additions = 0;
    multiplications = 0;
  }
};

} // namespace polygnition::dev
