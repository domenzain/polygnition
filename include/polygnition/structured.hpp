#pragma once

#include "polygnition/arithmetic.hpp"

namespace polygnition::polynomial {

// Return Q such that x^Residue Q(x^Stride) contains exactly the terms of P
// whose exponents equal Residue modulo Stride. Other residues are discarded.
// Owning storage follows the source's rebind policy; static sources stay
// static.
template <int Stride, int Residue, typename P>
  requires(Stride > 0 && Residue >= 0 && Residue < Stride &&
           detail::coefficient_polynomial_subject<P>)
[[nodiscard]] constexpr auto residue_coefficients(P const &p) {
  using traits = detail::polynomial_subject_traits_t<P>;
  constexpr int degree = traits::degree;
  constexpr int reduced_degree =
      degree < Residue ? 0 : (degree - Residue) / Stride;
  using result_type =
      typename traits::template rebind<typename traits::coefficient_type,
                                       reduced_degree>;
  constexpr auto kernel = []<typename Source>(Source const &source) {
    result_type result{};
    if constexpr (degree >= Residue) {
      for (int d = 0; d <= reduced_degree; ++d)
        result[detail::coefficient_storage_index(reduced_degree, d)] =
            source.coeff(Residue + Stride * d);
    }
    return result;
  };
  return detail::constexpr_lifted<kernel>(p);
}

} // namespace polygnition::polynomial
