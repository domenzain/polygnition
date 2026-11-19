#pragma once
#include "polygnition/util.hpp"
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace polygnition::polynomial::detail {
template <typename T>
struct motzkin_beta_chain_t {
  T leading;
  T a3;
  T a2;
  T a1;
  T a0;
  T beta0_input;
  T beta0;
  T beta0_product;
  T z;
  T beta0_z;
  T beta1;
  T two_beta1;
  T beta2;
  T beta1_product;
  T beta3;
};

// Adapt a quartic using TAOCP vol. 2, §4.6.4, eq. (10) (p. 490).
// beta0 through beta3 hold the book's α₀ through α₃, and leading holds α₄.
template <typename T>
[[nodiscard]] constexpr auto motzkin_beta_chain_unchecked(
    T leading, T c3, T c2, T c1, T c0) -> motzkin_beta_chain_t<T> {
  auto const inv_leading = T{1} / leading;
  auto const a3 = c3 * inv_leading;
  auto const a2 = c2 * inv_leading;
  auto const a1 = c1 * inv_leading;
  auto const a0 = c0 * inv_leading;

  auto const beta0_input = a3 - T{1};
  auto const beta0 = T{0.5} * beta0_input;
  auto const beta0_product = beta0 * (beta0 + T{1});
  auto const z = a2 - beta0_product;
  auto const beta0_z = beta0 * z;
  auto const beta1 = a1 - beta0_z;
  auto const two_beta1 = T{2} * beta1;
  auto const beta2 = z - two_beta1;
  auto const beta1_product = beta1 * (beta1 + beta2);
  auto const beta3 = a0 - beta1_product;

  return {leading,       a3,    a2,      a1,         a0,
          beta0_input,   beta0, beta0_product, z,    beta0_z,
          beta1,         two_beta1, beta2, beta1_product, beta3};
}

template <typename T>
[[nodiscard]] constexpr auto motzkin_beta_chain(T leading, T c3, T c2, T c1,
                                                T c0)
    -> motzkin_beta_chain_t<T> {
  if (leading == T{}) {
    throw std::invalid_argument{
        "polygnition Motzkin preprocessing requires a non-zero leading coefficient"};
  }
  return motzkin_beta_chain_unchecked(leading, c3, c2, c1, c0);
}

template <typename T>
[[nodiscard]] constexpr auto cancellation_ratio(T lhs, T rhs, T result) {
  auto const local_scale =
      std::max({T{1}, magnitude_bound<T>(lhs), magnitude_bound<T>(rhs)});
  auto const floor = std::numeric_limits<T>::epsilon() * local_scale;
  return local_scale / std::max(magnitude_bound<T>(result), floor);
}

template <typename T>
[[nodiscard]] constexpr auto motzkin_cancellation_estimate(
    T leading, T c3, T c2, T c1, T c0) -> T {
  auto const beta = motzkin_beta_chain_unchecked(leading, c3, c2, c1, c0);
  auto const coeff_scale =
      std::max({T{1}, magnitude_bound<T>(beta.a3), magnitude_bound<T>(beta.a2),
                magnitude_bound<T>(beta.a1), magnitude_bound<T>(beta.a0)});
  auto const beta_scale =
      std::max({magnitude_bound<T>(beta.beta0), magnitude_bound<T>(beta.z),
                magnitude_bound<T>(beta.beta1), magnitude_bound<T>(beta.beta2),
                magnitude_bound<T>(beta.beta3)});
  auto const cancellation = std::max({
      cancellation_ratio(beta.a3, T{1}, beta.beta0_input),
      cancellation_ratio(beta.a2, beta.beta0_product, beta.z),
      cancellation_ratio(beta.a1, beta.beta0_z, beta.beta1),
      cancellation_ratio(beta.z, beta.two_beta1, beta.beta2),
      cancellation_ratio(beta.a0, beta.beta1_product, beta.beta3)});
  return std::max(cancellation, beta_scale / coeff_scale);
}

template <typename T>
[[nodiscard]] constexpr auto motzkin_coefficients_are_safe(
    T leading, T c3, T c2, T c1, T c0) -> bool {
  // Roughly six lost decimal digits is where Motzkin's shorter recurrence stops
  // being a good automatic default. Users may still request poly::motzkin
  // explicitly for a preprocessed quartic whose domain is known to be benign.
  return motzkin_cancellation_estimate(leading, c3, c2, c1, c0) <= T{1.0e6};
}
} // namespace polygnition::polynomial::detail
