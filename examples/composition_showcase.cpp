// Compile a polynomial trajectory through a bivariate energy model.
// All symbolic construction, substitution, and chain-rule checks happen before
// the program runs. The runtime loop sees one ordinary dense polynomial.
#include <array>
#include <cmath>
#include <iostream>
#include <polygnition/arithmetic.hpp>
#include <polygnition/prepared.hpp>
#include <polygnition/taylor.hpp>
#include <type_traits>

namespace poly = polygnition::polynomial;

namespace {
constexpr auto t2 = poly::literal<2, 0, -1>();
constexpr auto t3 = poly::literal<4, 0, -3, 0>();
constexpr auto t6 = poly::literal<32, 0, -48, 0, 18, 0, -1>();

// Composition of Chebyshev maps multiplies their orders.
static_assert(t3(t2) == t6);
static_assert(t2(t3) == t6);
static_assert(std::is_empty_v<decltype(t3(t2))>);

// Nesting denotes independent variables: the outer polynomial is in x,
// and each coefficient is a polynomial in y.
using line = poly::polynomial_t<int, 1>;
constexpr auto x =
    poly::static_poly<poly::polynomial_t<line, 1>{line{0, 1}, line{0, 0}}>{};
constexpr auto y =
    poly::static_poly<poly::polynomial_t<line, 1>{line{0, 0}, line{1, 0}}>{};
constexpr auto energy = x * x + x * y + poly::constant<2> * y * y;

// Follow x(t)=T2(t), y(t)=T3(t). Substitution compiles the entire model
// down to one polynomial in t; trim removes only statically known padding.
constexpr auto along_path = poly::trim(energy(t2, t3));
constexpr auto expected = t2 * t2 + t2 * t3 + poly::constant<2> * t3 * t3;
static_assert(poly::same_polynomial(along_path, expected));
static_assert(std::is_empty_v<decltype(along_path)>);

// Differentiate the composed model, and independently apply the chain rule.
constexpr auto slope = poly::differentiate(along_path);
constexpr auto chain_rule =
    (poly::constant<2> * t2 + t3) * poly::differentiate(t2) +
    (t2 + poly::constant<4> * t3) * poly::differentiate(t3);
static_assert(poly::same_polynomial(slope, chain_rule));

constexpr auto jet = poly::series_expansion<2>(along_path, 0.25);
static_assert(jet.derivative<1>() == slope(0.25));
static_assert(jet.derivative<2>() == poly::differentiate(slope)(0.25));
} // namespace

int main() {
  auto const inputs = std::array{-0.75, -0.25, 0.0, 0.25, 0.75};
  auto outputs = std::array<double, inputs.size()>{};
  auto const evaluator = poly::prepare(poly::automatic, along_path,
                                       poly::for_throughput_argument<double>);
  (void)evaluator(poly::batch_input(inputs), poly::batch_output(outputs));
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    auto const t = inputs[i];
    if (std::abs(outputs[i] - energy(t2(t), t3(t))) > 1e-12) {
      return 1;
    }
    std::cout << "t=" << t << ": energy=" << outputs[i]
              << ", slope=" << slope(t) << '\n';
  }
}
