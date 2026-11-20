#include <polygnition/dense_product.hpp>
#include <polygnition/fft_product.hpp>
#include <cmath>
#include <iostream>

int main() {
  namespace poly = polygnition::polynomial;
  // Cascading two moving-average filters convolves their impulse responses.
  // Coefficient k is the fraction of the original impulse arriving k ticks later.
  poly::polynomial_t<double, 63> short_average{};
  poly::polynomial_t<double, 95> long_average{};
  short_average.fill(1. / 64);
  long_average.fill(1. / 96);
  auto cascade = poly::multiply_karatsuba(short_average, long_average);
  auto fft = poly::prepare_fft_product<158>()(short_average, long_average);
  for (int k = 0; k <= cascade.degree; ++k) {
    auto overlap = std::min({k + 1, 64, 159 - k});
    if (std::abs(fft.coeff(k) - overlap / (64. * 96)) > 1e-15) return 2;
    if (std::abs(cascade.coeff(k) - overlap / (64. * 96)) > 1e-15) return 1;
  }
  std::cout << "Cascade length: " << cascade.size()
            << " samples; peak impulse response: " << cascade.coeff(63) << '\n';
}
