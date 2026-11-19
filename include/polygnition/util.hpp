#pragma once
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace polygnition {
namespace detail {
#if defined(__GNUC__) || defined(__clang__)
#define POLYGNITION_DETAIL_ALWAYS_INLINE [[gnu::always_inline]] inline
#else
#define POLYGNITION_DETAIL_ALWAYS_INLINE inline
#endif

struct tag_invoke_t {
  template <typename Tag, typename... Args>
    requires requires(Tag &&tag, Args &&...args) {
      tag_invoke(std::forward<Tag>(tag), std::forward<Args>(args)...);
    }
  // trampoline
  POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
  operator()(Tag &&tag, Args &&...args) const
      noexcept(noexcept(tag_invoke(std::forward<Tag>(tag),
                                   std::forward<Args>(args)...))) {
    return tag_invoke(std::forward<Tag>(tag), std::forward<Args>(args)...);
  }
};

// NOTE: must follow tag_invoke_t definition due to GCC bug affecting
// requires-clause name lookup.
void tag_invoke() = delete; // poison-pill

} // namespace detail

inline namespace customization { // dispatch to user-provided overload
                                 // tag_invoke(tag, args...)
inline constexpr detail::tag_invoke_t tag_invoke{};
}

template <typename T>
concept arithmetic = std::is_arithmetic_v<std::remove_cvref_t<T>>;


namespace detail {
template <typename T>
inline constexpr auto has_native_fma_v = [] {
  using value_type = std::remove_cvref_t<T>;
  if constexpr (std::same_as<value_type, float>) {
#if defined(FP_FAST_FMAF) || defined(__FMA__) || defined(__AVX512F__) || \
    defined(__ARM_FEATURE_FMA) || defined(__aarch64__)
    return true;
#else
    return false;
#endif
  } else if constexpr (std::same_as<value_type, double>) {
#if defined(FP_FAST_FMA) || defined(__FMA__) || defined(__AVX512F__) || \
    defined(__ARM_FEATURE_FMA) || defined(__aarch64__)
    return true;
#else
    return false;
#endif
  } else if constexpr (std::same_as<value_type, long double>) {
#if defined(FP_FAST_FMAL)
    return true;
#else
    return false;
#endif
  } else {
    return false;
  }
}();
} // namespace detail

template <typename T> struct fma_traits {
  static constexpr auto is_fused = detail::has_native_fma_v<T>;
};

template <typename T>
inline constexpr auto fma_is_fused_v =
    fma_traits<std::remove_cvref_t<T>>::is_fused;

namespace detail {
template <typename A, typename B, typename C>
  requires requires(A &&a, B &&b, C &&c) {
    std::forward<A>(a) * std::forward<B>(b) + std::forward<C>(c);
  }
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
fma_fallback(A &&a, B &&b, C &&c)
    noexcept(noexcept(std::forward<A>(a) * std::forward<B>(b) +
                      std::forward<C>(c))) {
  using a_type = std::remove_cvref_t<A>;
  using b_type = std::remove_cvref_t<B>;
  using c_type = std::remove_cvref_t<C>;

  if constexpr (arithmetic<a_type> && arithmetic<b_type> &&
                arithmetic<c_type>) {
    using result_type = std::common_type_t<a_type, b_type, c_type>;
    if constexpr (std::floating_point<result_type>) {
      auto const lhs = static_cast<result_type>(std::forward<A>(a));
      auto const rhs = static_cast<result_type>(std::forward<B>(b));
      auto const addend = static_cast<result_type>(std::forward<C>(c));
      if (std::is_constant_evaluated() ||
          !fma_is_fused_v<result_type>) {
        return (lhs * rhs) + addend;
      }
      return std::fma(lhs, rhs, addend);
    } else {
      return std::forward<A>(a) * std::forward<B>(b) +
             std::forward<C>(c);
    }
  } else {
    return std::forward<A>(a) * std::forward<B>(b) + std::forward<C>(c);
  }
}
} // namespace detail

struct fma_t {
  template <typename A, typename B, typename C>
    requires requires(fma_t const &self, A &&a, B &&b, C &&c) {
      polygnition::tag_invoke(self, std::forward<A>(a), std::forward<B>(b),
                              std::forward<C>(c));
    }
  [[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr decltype(auto)
  operator()(A &&a, B &&b, C &&c) const
      noexcept(noexcept(polygnition::tag_invoke(
          *this, std::forward<A>(a), std::forward<B>(b),
          std::forward<C>(c)))) {
    return polygnition::tag_invoke(*this, std::forward<A>(a),
                                   std::forward<B>(b), std::forward<C>(c));
  }

  template <typename A, typename B, typename C>
    requires(!requires(fma_t const &self, A &&a, B &&b, C &&c) {
               polygnition::tag_invoke(self, std::forward<A>(a),
                                       std::forward<B>(b),
                                       std::forward<C>(c));
             }) &&
            requires(A &&a, B &&b, C &&c) {
              detail::fma_fallback(std::forward<A>(a), std::forward<B>(b),
                                   std::forward<C>(c));
            }
  [[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr decltype(auto)
  operator()(A &&a, B &&b, C &&c) const
      noexcept(noexcept(detail::fma_fallback(
          std::forward<A>(a), std::forward<B>(b), std::forward<C>(c)))) {
    return detail::fma_fallback(std::forward<A>(a), std::forward<B>(b),
                                std::forward<C>(c));
  }

  template <typename T>
    requires requires(fma_t const &fma_op, T a, T b, T c) {
      {
        fma_op(-a, b, fma_op(a, b, c))
      } -> std::convertible_to<T>;
    }
  [[nodiscard]] friend constexpr auto
  tag_invoke(fma_t fma_op, std::complex<T> accum, std::complex<T> raw,
             std::complex<T> coeff)
      noexcept(noexcept(std::complex<T>{
          fma_op(-accum.imag(), raw.imag(),
                 fma_op(accum.real(), raw.real(), coeff.real())),
          fma_op(accum.imag(), raw.real(),
                 fma_op(accum.real(), raw.imag(), coeff.imag()))}))
      -> std::complex<T> {
    return {fma_op(-accum.imag(), raw.imag(),
                   fma_op(accum.real(), raw.real(), coeff.real())),
            fma_op(accum.imag(), raw.real(),
                   fma_op(accum.real(), raw.imag(), coeff.imag()))};
  }

  template <typename T, typename U>
    requires(!std::same_as<std::remove_cvref_t<U>, std::complex<T>>) &&
            requires(fma_t const &fma_op, T accum, U const &raw, T coeff) {
      { fma_op(accum, raw, coeff) } -> std::convertible_to<T>;
    }
  [[nodiscard]] friend constexpr auto
  tag_invoke(fma_t fma_op, std::complex<T> accum, U const &raw,
             std::complex<T> coeff)
      noexcept(noexcept(std::complex<T>{
          fma_op(accum.real(), raw, coeff.real()),
          fma_op(accum.imag(), raw, coeff.imag())}))
      -> std::complex<T> {
    return {fma_op(accum.real(), raw, coeff.real()),
            fma_op(accum.imag(), raw, coeff.imag())};
  }
};

inline constexpr fma_t fma{};

template <typename T>
struct split_complex {
  using value_type = T;

  T real{};
  T imag{};

  constexpr split_complex() noexcept = default;
  constexpr explicit(false) split_complex(T r) noexcept : real(r), imag{} {}
  constexpr split_complex(T r, T i) noexcept : real(r), imag(i) {}

  friend constexpr auto operator+(split_complex a, split_complex b) noexcept
      -> split_complex {
    return {a.real + b.real, a.imag + b.imag};
  }

  friend constexpr auto operator-(split_complex a, split_complex b) noexcept
      -> split_complex {
    return {a.real - b.real, a.imag - b.imag};
  }

  friend constexpr auto operator-(split_complex a) noexcept -> split_complex {
    return {-a.real, -a.imag};
  }

  friend constexpr auto operator*(split_complex a, split_complex b) noexcept
      -> split_complex {
    return {(a.real * b.real) - (a.imag * b.imag),
            (a.real * b.imag) + (a.imag * b.real)};
  }

  friend constexpr auto operator/(split_complex a, split_complex b) noexcept
      -> split_complex {
    auto const norm = (b.real * b.real) + (b.imag * b.imag);
    return {((a.real * b.real) + (a.imag * b.imag)) / norm,
            ((a.imag * b.real) - (a.real * b.imag)) / norm};
  }

  [[nodiscard]] friend constexpr auto tag_invoke(fma_t, split_complex accum,
                                                 split_complex raw,
                                                 split_complex coeff)
      noexcept(noexcept(split_complex{
          detail::fma_fallback(-accum.imag, raw.imag,
                               detail::fma_fallback(accum.real, raw.real,
                                                    coeff.real)),
          detail::fma_fallback(accum.imag, raw.real,
                               detail::fma_fallback(accum.real, raw.imag,
                                                    coeff.imag))}))
      -> split_complex {
    return {polygnition::fma(-accum.imag, raw.imag,
                             polygnition::fma(accum.real, raw.real,
                                              coeff.real)),
            polygnition::fma(accum.imag, raw.real,
                             polygnition::fma(accum.real, raw.imag,
                                              coeff.imag))};
  }

  template <typename U>
    requires requires(split_complex accum, U const &raw, split_complex coeff) {
      { detail::fma_fallback(accum.real, raw, coeff.real) } ->
          std::convertible_to<T>;
      { detail::fma_fallback(accum.imag, raw, coeff.imag) } ->
          std::convertible_to<T>;
    }
  [[nodiscard]] friend constexpr auto tag_invoke(fma_t, split_complex accum,
                                                 U const &raw,
                                                 split_complex coeff)
      noexcept(noexcept(split_complex{
          detail::fma_fallback(accum.real, raw, coeff.real),
          detail::fma_fallback(accum.imag, raw, coeff.imag)})) -> split_complex {
    return {polygnition::fma(accum.real, raw, coeff.real),
            polygnition::fma(accum.imag, raw, coeff.imag)};
  }
};

template <typename> struct is_split_complex : std::false_type {};
template <typename T>
struct is_split_complex<split_complex<T>> : std::true_type {};
template <typename T>
inline constexpr bool is_split_complex_v =
    is_split_complex<std::remove_cvref_t<T>>::value;
template <typename T>
concept split_complex_like = is_split_complex_v<T>;


template <typename T>
concept simd_like =
    requires(std::remove_cvref_t<T> value,
             typename std::remove_cvref_t<T>::value_type scalar) {
      typename std::remove_cvref_t<T>::value_type;
      { std::remove_cvref_t<T>::size() } -> std::convertible_to<std::size_t>;
      std::remove_cvref_t<T>{scalar};
      { value + value } -> std::same_as<std::remove_cvref_t<T>>;
      { value - value } -> std::same_as<std::remove_cvref_t<T>>;
      { value * value } -> std::same_as<std::remove_cvref_t<T>>;
    };

template <typename T> struct scalar_value_type {
  using type = std::remove_cvref_t<T>;
};

template <simd_like T> struct scalar_value_type<T> {
  using type = typename std::remove_cvref_t<T>::value_type;
};

template <typename T>
using scalar_value_type_t =
    typename scalar_value_type<std::remove_cvref_t<T>>::type;

template <typename> struct is_complex : std::false_type {};
template <typename T> struct is_complex<std::complex<T>> : std::true_type {};
template <typename T>
inline constexpr bool is_complex_v =
    is_complex<std::remove_cvref_t<T>>::value;
template <typename T>
concept complex = is_complex_v<T>;

template <typename T>
concept ring_ops = std::semiregular<T> && requires(T a, T b) {
  T{};
  { a + b } -> std::convertible_to<T>;
  { a - b } -> std::convertible_to<T>;
  { -a } -> std::convertible_to<T>;
  { a * b } -> std::convertible_to<T>;
};

template <typename T>
concept closed_ring = std::regular<T> && ring_ops<T>;

} // namespace polygnition

namespace polygnition::polynomial::detail {
template <typename Bound, typename T>
[[nodiscard]] constexpr auto magnitude_bound(T const &value) -> Bound {
  using value_type = std::remove_cvref_t<T>;
  if constexpr (::polygnition::split_complex_like<value_type>) {
    return magnitude_bound<Bound>(value.real) +
           magnitude_bound<Bound>(value.imag);
  } else if constexpr (::polygnition::complex<value_type>) {
    return magnitude_bound<Bound>(value.real()) +
           magnitude_bound<Bound>(value.imag());
  } else if constexpr (::polygnition::simd_like<value_type> && requires {
                         value[std::size_t{}];
                       }) {
    auto out = Bound{};
    for (auto i = std::size_t{}; i < value_type::size(); ++i) {
      auto const lane = magnitude_bound<Bound>(value[i]);
      out = out < lane ? lane : out;
    }
    return out;
  } else {
    auto const scalar = static_cast<Bound>(value);
    if constexpr (std::is_unsigned_v<std::remove_cvref_t<decltype(scalar)>>) {
      return scalar;
    } else {
      return scalar < Bound{} ? -scalar : scalar;
    }
  }
}
} // namespace polygnition::polynomial::detail
