// Count scalar arithmetic through the same Horner/FMA fold in two algebras.
// This is an operation count, not an estimate of processor instructions or
// time.
#include <iostream>
#include <polygnition/dev/helpers.hpp>
#include <polygnition/taylor.hpp>
#include <stdexcept>

namespace poly = polygnition::polynomial;
using counted = polygnition::dev::counted_scalar;

template <int Degree, int Order> void compare_grading() {
  poly::polynomial_t<counted, Degree> p{};
  poly::polynomial_t<counted, Order> argument{};
  poly::taylor_series<counted, Order> jet{};
  for (int i = 0; i <= Degree; ++i)
    p[i] = counted{i % 2 ? -1 : 1};
  // The monomial argument keeps every integer coefficient bounded by one.
  // These are runtime coefficient types: the dense kernels still visit zeros.
  argument[0] = counted{1};
  jet[0] = counted{1};

  counted::reset_counts();
  auto const full = poly::evaluate(poly::horner, p, argument);
  auto const full_products = counted::multiplications;
  auto const full_additions = counted::additions;
  static_assert(decltype(full)::degree == Degree * Order);

  counted::reset_counts();
  auto const truncated = poly::evaluate(poly::horner, p, jet);
  auto const jet_products = counted::multiplications;
  auto const jet_additions = counted::additions;
  static_assert(decltype(truncated)::degree == Order);
  for (int i = 0; i <= Order; ++i) {
    if (truncated.coeff(i) != full.coeff(i))
      throw std::logic_error{
          "Taylor coefficients differ from full composition"};
  }

  std::cout << Degree << ',' << Order << ",polynomial,"
            << decltype(full)::degree << ',' << full_products << ','
            << full_additions << '\n';
  std::cout << Degree << ',' << Order << ",taylor,"
            << decltype(truncated)::degree << ',' << jet_products << ','
            << jet_additions << '\n';
}

template <int Degree> void orders() {
  compare_grading<Degree, 1>();
  compare_grading<Degree, 2>();
  compare_grading<Degree, 4>();
}

int main() {
  std::cout << "outer_degree,argument_order,algebra,result_degree,products,"
               "additions\n";
  orders<1>();
  orders<2>();
  orders<4>();
  orders<8>();
  orders<16>();
  orders<32>();
}
