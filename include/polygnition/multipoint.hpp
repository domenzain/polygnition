#pragma once
#include "polygnition/arithmetic.hpp"
#include <array>
#include <concepts>
#include <cstddef>
#include <span>
#include <type_traits>
#include <utility>

namespace polygnition::polynomial {
namespace detail {

// Each child factor divides its parent. Reducing at a parent therefore
// preserves every value at its descendant nodes (TAOCP vol. 2, §4.6.4, p. 505).
template <typename T, std::size_t Count> struct subproduct_tree {
  static constexpr auto split = Count / 2;
  subproduct_tree<T, split> left;
  subproduct_tree<T, Count - split> right;
  polynomial_t<T, static_cast<int>(Count)> factor;

  constexpr explicit subproduct_tree(std::span<const T, Count> nodes)
      : left(nodes.template first<split>()), right(nodes.template subspan<split>()),
        factor(left.factor * right.factor) {}

  template <typename P, typename R>
  constexpr void collect(P const &p, R *output) const {
    if constexpr (polynomial_subject_traits_t<P>::degree >= Count) {
      auto reduced = remainder_monic(p, factor);
      left.collect(reduced, output);
      right.collect(reduced, output + split);
    } else {
      left.collect(p, output);
      right.collect(p, output + split);
    }
  }
};

template <typename T> struct subproduct_tree<T, 1> {
  polynomial_t<T, 1> factor;
  constexpr explicit subproduct_tree(std::span<const T, 1> nodes)
      : factor{lift_coefficient<T>(1), T{} - nodes.front()} {}
  template <typename P, typename R>
  constexpr void collect(P const &p, R *output) const {
    *output = evaluate(horner, p, T{} - factor[1]);
  }
};
template <typename T> struct tree_word : std::type_identity<T> {};
template <std::integral T>
struct tree_word<T> : std::type_identity<std::make_unsigned_t<decltype(+T{})>> {};

// Custom coefficient types promise exact ring arithmetic. Built-in floating
// values have an inspectable scalar component, including complex values.
template <typename T>
concept remainder_tree_ring = closed_ring<T> && !std::floating_point<scalar_component_t<T>>
                             && !std::same_as<T, bool>;
} // namespace detail

// Repeated evaluation on the same exact grid. Floating subproduct coefficients
// can cancel catastrophically even for x^64 near one. Use prepared Horner for
// floating data. Built-in integers compute in a residue ring of word size.
template <detail::remainder_tree_ring T, std::size_t Count>
  requires (Count > 0)
class remainder_tree {
  using W = typename detail::tree_word<T>::type;
  detail::subproduct_tree<W, Count> tree_;

public:
  constexpr explicit remainder_tree(std::array<T, Count> const &nodes)
      : tree_([&] {
          if constexpr (std::same_as<T, W>) {
            return detail::subproduct_tree<W, Count>{nodes};
          } else {
            std::array<W, Count> words{};
            std::copy(nodes.begin(), nodes.end(), words.begin());
            return detail::subproduct_tree<W, Count>{words};
          }
        }()) {}

  template <detail::extended_polynomial_operand P>
    requires std::same_as<detail::polynomial_coefficient_t<P>, T>
  [[nodiscard]] constexpr auto operator()(P const &p) const {
    std::array<W, Count> values{};
    if constexpr (std::same_as<T, W>) {
      tree_.collect(p, values.data());
      return values;
    } else {
      using wide_poly = polynomial_t<W, detail::polynomial_subject_traits_t<P>::degree>;
      auto coefficients = detail::transform_graded_value<wide_poly>(p, std::identity{});
      tree_.collect(coefficients, values.data());
      std::array<T, Count> result{};
      std::copy(values.begin(), values.end(), result.begin());
      return result;
    }
  }
};

template <detail::remainder_tree_ring T, std::size_t Count> requires (Count > 0)
[[nodiscard]] constexpr auto prepare_remainder_tree(std::array<T, Count> const &nodes) {
  return remainder_tree<T, Count>{nodes};
}
} // namespace polygnition::polynomial
