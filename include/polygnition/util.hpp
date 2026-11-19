#pragma once
#include <cmath>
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

};

inline constexpr fma_t fma{};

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
