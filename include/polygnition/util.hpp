#pragma once
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <ranges>
#include <span>
#include <type_traits>
#include <utility>

#if defined(__FMA__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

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

template <typename T>
concept numeric = arithmetic<T> && !std::same_as<std::remove_cvref_t<T>, bool>;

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

namespace detail {
template <std::size_t N>
inline constexpr auto is_power_of_two_v = N != 0 && ((N & (N - 1)) == 0);

#if defined(__AVX512F__)
inline constexpr auto native_lane_max_bytes = std::size_t{64};
#elif defined(__AVX__)
inline constexpr auto native_lane_max_bytes = std::size_t{32};
#elif defined(__SSE2__) || defined(__ARM_NEON) || defined(__ARM_NEON__) || \
    defined(__aarch64__)
inline constexpr auto native_lane_max_bytes = std::size_t{16};
#else
inline constexpr auto native_lane_max_bytes = std::size_t{0};
#endif

template <typename T, std::size_t W>
inline constexpr auto use_native_lane_storage_v =
    numeric<T> && W > 1 &&
    is_power_of_two_v<sizeof(std::remove_cvref_t<T>) * W> &&
    sizeof(std::remove_cvref_t<T>) * W <= native_lane_max_bytes;

#if defined(__GNUC__) || defined(__clang__)
template <typename T, std::size_t W>
struct native_lane_storage {
  using type __attribute__((vector_size(sizeof(T) * W))) = T;
};
#endif

template <typename T, std::size_t W,
          bool Native =
#if defined(__GNUC__) || defined(__clang__)
              use_native_lane_storage_v<T, W>
#else
              false
#endif
          >
struct lane_storage {
  using type = std::array<T, W>;
};

#if defined(__GNUC__) || defined(__clang__)
template <typename T, std::size_t W>
struct lane_storage<T, W, true> {
  using type = typename native_lane_storage<T, W>::type;
};
#endif
} // namespace detail

template <typename T, std::size_t W>
  requires(W > 0) && numeric<T>
struct lanes {
  using value_type = T;
  static constexpr auto uses_native_storage =
#if defined(__GNUC__) || defined(__clang__)
      detail::use_native_lane_storage_v<T, W>;
#else
      false;
#endif
  using storage_type = typename detail::lane_storage<T, W>::type;
  storage_type v{};

  [[nodiscard]] static constexpr auto size() noexcept -> std::size_t { return W; }

  constexpr lanes() noexcept = default;

  constexpr explicit(false) lanes(T scalar) noexcept {
    if constexpr (uses_native_storage) {
      for (auto i = std::size_t{}; i < W; ++i) {
        v[i] = scalar;
      }
    } else {
      v.fill(scalar);
    }
  }

  template <typename U>
    requires(!std::same_as<T, std::remove_cvref_t<U>>) && numeric<U> &&
            std::convertible_to<U, T>
  constexpr explicit(false) lanes(lanes<U, W> other) noexcept {
    for (auto i = std::size_t{}; i < W; ++i) {
      v[i] = static_cast<T>(other[i]);
    }
  }

  constexpr explicit lanes(storage_type raw) noexcept
    requires uses_native_storage
      : v(raw) {}

  [[nodiscard]] static constexpr auto load(T const *ptr) noexcept -> lanes {
    lanes out{};
    for (auto i = std::size_t{}; i < W; ++i) {
      out.v[i] = ptr[i];
    }
    return out;
  }

  template <typename U>
    requires numeric<U> && std::convertible_to<T, U>
  constexpr void store(U *ptr) const noexcept {
    for (auto i = std::size_t{}; i < W; ++i) {
      ptr[i] = static_cast<U>(v[i]);
    }
  }

  struct native_lane_reference {
    storage_type *storage;
    std::size_t index;

    [[nodiscard]] constexpr operator T() const noexcept {
      return (*storage)[index];
    }

    constexpr auto operator=(T value) const noexcept
        -> native_lane_reference const & {
      (*storage)[index] = value;
      return *this;
    }

    constexpr auto operator=(native_lane_reference other) const noexcept
        -> native_lane_reference const & {
      return *this = static_cast<T>(other);
    }
  };

  [[nodiscard]] constexpr auto operator[](std::size_t i) const noexcept -> T {
    return v[i];
  }

  [[nodiscard]] constexpr decltype(auto) operator[](std::size_t i) noexcept {
    if constexpr (uses_native_storage) {
      return native_lane_reference{&v, i};
    } else {
      return (v[i]);
    }
  }

private:
  template <typename Fn, typename... Inputs>
  [[nodiscard]] static constexpr auto apply(Fn const &fn,
                                          Inputs const &...inputs) noexcept
      -> lanes {
    if constexpr (uses_native_storage) {
      return lanes{fn(inputs...)};
    } else {
      return apply_scalar(fn, inputs...);
    }
  }

  template <typename Fn, typename... Inputs>
  [[nodiscard]] static constexpr auto apply_scalar(
      Fn const &fn, Inputs const &...inputs) noexcept -> lanes {
    lanes out{};
    for (auto i = std::size_t{}; i < W; ++i) {
      out.v[i] = fn(static_cast<T>(inputs[i])...);
    }
    return out;
  }

public:
  friend constexpr auto operator+(lanes a, lanes b) noexcept -> lanes {
    return apply([](auto lhs, auto rhs) { return lhs + rhs; }, a.v, b.v);
  }

  friend constexpr auto operator-(lanes a, lanes b) noexcept -> lanes {
    return apply([](auto lhs, auto rhs) { return lhs - rhs; }, a.v, b.v);
  }

  friend constexpr auto operator-(lanes a) noexcept -> lanes {
    return apply([](auto value) { return -value; }, a.v);
  }

  friend constexpr auto operator*(lanes a, lanes b) noexcept -> lanes {
    return apply([](auto lhs, auto rhs) { return lhs * rhs; }, a.v, b.v);
  }

  friend constexpr auto operator/(lanes a, lanes b) noexcept -> lanes {
    return apply([](auto lhs, auto rhs) { return lhs / rhs; }, a.v, b.v);
  }

  [[nodiscard]] friend constexpr auto tag_invoke(fma_t, lanes a, lanes b,
                                                  lanes c) noexcept -> lanes {
    if (!std::is_constant_evaluated()) {
#if defined(__FMA__)
      if constexpr (uses_native_storage && std::same_as<T, float> && W == 4) {
        return lanes{std::bit_cast<storage_type>(_mm_fmadd_ps(
            std::bit_cast<__m128>(a.v), std::bit_cast<__m128>(b.v),
            std::bit_cast<__m128>(c.v)))};
      } else if constexpr (uses_native_storage && std::same_as<T, float> &&
                           W == 8) {
        return lanes{std::bit_cast<storage_type>(_mm256_fmadd_ps(
            std::bit_cast<__m256>(a.v), std::bit_cast<__m256>(b.v),
            std::bit_cast<__m256>(c.v)))};
      } else if constexpr (uses_native_storage && std::same_as<T, double> &&
                           W == 2) {
        return lanes{std::bit_cast<storage_type>(_mm_fmadd_pd(
            std::bit_cast<__m128d>(a.v), std::bit_cast<__m128d>(b.v),
            std::bit_cast<__m128d>(c.v)))};
      } else if constexpr (uses_native_storage && std::same_as<T, double> &&
                           W == 4) {
        return lanes{std::bit_cast<storage_type>(_mm256_fmadd_pd(
            std::bit_cast<__m256d>(a.v), std::bit_cast<__m256d>(b.v),
            std::bit_cast<__m256d>(c.v)))};
      }
#endif
#if defined(__AVX512F__)
      if constexpr (uses_native_storage && std::same_as<T, float> && W == 16) {
        return lanes{std::bit_cast<storage_type>(_mm512_fmadd_ps(
            std::bit_cast<__m512>(a.v), std::bit_cast<__m512>(b.v),
            std::bit_cast<__m512>(c.v)))};
      } else if constexpr (uses_native_storage && std::same_as<T, double> &&
                           W == 8) {
        return lanes{std::bit_cast<storage_type>(_mm512_fmadd_pd(
            std::bit_cast<__m512d>(a.v), std::bit_cast<__m512d>(b.v),
            std::bit_cast<__m512d>(c.v)))};
      }
#endif
    }

    return apply_scalar(
        [](T lhs, T rhs, T addend) {
          return polygnition::fma(lhs, rhs, addend);
        },
        a.v, b.v, c.v);
  }
};

template <typename T, std::size_t W> struct fma_traits<lanes<T, W>> {
  static constexpr auto is_fused = fma_is_fused_v<T>;
};

template <typename T>
struct split_complex {
  using value_type = T;

  T real{};
  T imag{};

  constexpr split_complex() noexcept = default;
  constexpr explicit(false) split_complex(T r) noexcept : real(r), imag{} {}
  constexpr split_complex(T r, T i) noexcept : real(r), imag(i) {}
  friend constexpr bool operator==(split_complex const &, split_complex const &) = default;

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

namespace detail {
template <typename Lane, typename Scalar>
concept split_complex_lane_loadable = requires(Lane lane, Scalar scalar) {
  { Lane::size() } -> std::convertible_to<std::size_t>;
  lane[std::size_t{}] = scalar;
};

template <typename Lane, typename Scalar>
concept split_complex_lane_storable = requires(Lane const lane, Scalar scalar) {
  { Lane::size() } -> std::convertible_to<std::size_t>;
  static_cast<Scalar>(lane[std::size_t{}]);
  scalar = static_cast<Scalar>(lane[std::size_t{}]);
};

template <typename Lane, typename Scalar>
  requires split_complex_lane_loadable<Lane, Scalar>
[[nodiscard]] constexpr auto
load_split_complex_aos(split_complex<Scalar> const *ptr) noexcept
    -> split_complex<Lane> {
  split_complex<Lane> out{};
  for (auto i = std::size_t{}; i < Lane::size(); ++i) {
    out.real[i] = ptr[i].real;
    out.imag[i] = ptr[i].imag;
  }
  return out;
}

template <typename Lane, typename Scalar>
  requires split_complex_lane_loadable<Lane, Scalar>
[[nodiscard]] constexpr auto load_split_complex_soa(
    Scalar const *real_ptr, Scalar const *imag_ptr) noexcept
    -> split_complex<Lane> {
  split_complex<Lane> out{};
  for (auto i = std::size_t{}; i < Lane::size(); ++i) {
    out.real[i] = real_ptr[i];
    out.imag[i] = imag_ptr[i];
  }
  return out;
}

template <typename Lane, typename Scalar>
  requires split_complex_lane_storable<Lane, Scalar>
constexpr void store_split_complex_aos(split_complex<Lane> const &z,
                                       split_complex<Scalar> *ptr) noexcept {
  for (auto i = std::size_t{}; i < Lane::size(); ++i) {
    ptr[i] = split_complex<Scalar>{static_cast<Scalar>(z.real[i]),
                                   static_cast<Scalar>(z.imag[i])};
  }
}

template <typename Lane, typename Scalar>
  requires split_complex_lane_storable<Lane, Scalar>
constexpr void store_split_complex_soa(split_complex<Lane> const &z,
                                       Scalar *real_ptr,
                                       Scalar *imag_ptr) noexcept {
  for (auto i = std::size_t{}; i < Lane::size(); ++i) {
    real_ptr[i] = static_cast<Scalar>(z.real[i]);
    imag_ptr[i] = static_cast<Scalar>(z.imag[i]);
  }
}
} // namespace detail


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

namespace detail {
template <typename R> struct is_span : std::false_type {};
template <typename T, std::size_t Extent>
struct is_span<std::span<T, Extent>> : std::true_type {};
template <typename R>
inline constexpr bool is_span_v = is_span<std::remove_cvref_t<R>>::value;

template <typename R>
concept sized_contiguous_range =
    std::ranges::contiguous_range<R> && std::ranges::sized_range<R>;

template <typename R>
concept writable_sized_contiguous_range =
    sized_contiguous_range<R> &&
    (!std::is_const_v<
        std::remove_reference_t<std::ranges::range_reference_t<R>>>);

template <typename R>
concept writable_sized_contiguous_lvalue_range =
    std::is_lvalue_reference_v<R> && writable_sized_contiguous_range<R>;

template <sized_contiguous_range R>
[[nodiscard]] constexpr auto span_from_range(R &&range) {
  using value_type = std::remove_cvref_t<std::ranges::range_value_t<R>>;
  return std::span<value_type const>{std::ranges::data(range),
                                     std::ranges::size(range)};
}

template <writable_sized_contiguous_range R>
[[nodiscard]] constexpr auto writable_span_from_range(R &&range) {
  using value_type = std::remove_cvref_t<std::ranges::range_value_t<R>>;
  return std::span<value_type>{std::ranges::data(range),
                               std::ranges::size(range)};
}
} // namespace detail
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
