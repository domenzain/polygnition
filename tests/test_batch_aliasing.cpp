#include <array>
#include <boost/ut.hpp>
#include <complex>
#include <polygnition/prepared.hpp>
#include <span>
#include <stdexcept>

namespace poly = polygnition::polynomial;
namespace ut = boost::ut;

namespace {
template <typename F> bool rejects_overlap(F operation) {
  try {
    operation();
  } catch (std::invalid_argument const &) {
    return true;
  }
  return false;
}

constexpr auto p = poly::literal<0.125, -0.25, 0.5, -1.0, 2.0>();
using complex = std::complex<double>;

template <typename T, typename Algorithm>
void check_contiguous(Algorithm algorithm) {
  auto storage = std::array<T, 34>{};
  for (std::size_t i = 0; i < storage.size(); ++i)
    storage[i] = T{static_cast<double>(i) / 64.0};
  auto const original = storage;
  for (int direction : {-1, 1}) {
    auto input = std::span<T const>{storage.data() + (direction < 0), 17};
    auto output = std::span<T>{storage.data() + (direction > 0), 17};
    ut::expect(rejects_overlap(
        [&] { (void)poly::evaluate(algorithm, p, input, output); }));
    ut::expect(storage == original); // Validation precedes the first store.
  }

  auto const prepared = poly::prepare(algorithm, p);
  (void)prepared(poly::batch_input(storage), poly::batch_output(storage));
  for (std::size_t i = 0; i < storage.size(); ++i)
    ut::expect(std::abs(storage[i] -
                        poly::evaluate(algorithm, p, original[i])) < 1e-14);

  storage = original;
  // Adjacent ranges share a boundary, but no elements.
  (void)poly::evaluate(algorithm, p, std::span<T const>{storage.data(), 17},
                       std::span<T>{storage.data() + 17, 17});
  for (std::size_t i = 0; i < 17; ++i)
    ut::expect(std::abs(storage[i + 17] -
                        poly::evaluate(algorithm, p, original[i])) < 1e-14);
}
} // namespace

int main() {
  ut::test("contiguous_batches_validate_overlap_before_writing") = [] {
    check_contiguous<double>(poly::horner);
    check_contiguous<complex>(poly::knuth);
  };

  ut::test("split_batches_validate_each_input_and_output_channel") = [] {
    auto real = std::array<double, 18>{};
    auto imag = std::array<double, 18>{};
    auto out = std::array<double, 18>{};
    for (std::size_t i = 0; i < real.size(); ++i) {
      real[i] = static_cast<double>(i) / 64.0;
      imag[i] = 0.125;
    }
    auto const before_real = real;
    auto const before_imag = imag;
    auto const input = poly::split_complex_input(real, imag);
    ut::expect(rejects_overlap([&] {
      (void)poly::evaluate(poly::horner, p, input,
                           poly::split_complex_output(imag, real));
    }));
    ut::expect(rejects_overlap([&] {
      (void)poly::evaluate(poly::knuth, p, input,
                           poly::split_complex_output(out, out));
    }));
    auto input_real = std::span<double const>{real.data(), 17};
    auto input_imag = std::span<double const>{imag.data(), 17};
    auto output_real = std::span<double>{real.data() + 1, 17};
    auto output_imag = std::span<double>{out.data(), 17};
    ut::expect(rejects_overlap([&] {
      (void)poly::evaluate(
          poly::horner, p, poly::split_complex_input(input_real, input_imag),
          poly::split_complex_output(output_real, output_imag));
    }));
    ut::expect(real == before_real && imag == before_imag);
    ut::expect(out == std::array<double, 18>{});

    (void)poly::evaluate(poly::knuth, p, input,
                         poly::split_complex_output(real, imag));
    for (std::size_t i = 0; i < real.size(); ++i) {
      auto const reference = poly::evaluate(
          poly::knuth, p, complex{before_real[i], before_imag[i]});
      ut::expect(std::abs(complex{real[i], imag[i]} - reference) < 1e-14);
    }
  };
}
