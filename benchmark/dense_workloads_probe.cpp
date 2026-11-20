#include <polygnition/barycentric.hpp>
#include <polygnition/chirp.hpp>
#include <polygnition/dense_product.hpp>
#include <polygnition/fft_product.hpp>
#include <polygnition/multipoint.hpp>
#include <polygnition/newton.hpp>
#include <polygnition/prime_field.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <string_view>

namespace poly = polygnition::polynomial;

// Make the entire result observable without timing a checksum traversal.
template <typename T> void consume(T const &value) {
  __asm__ volatile("" : : "m"(value) : "memory");
}

template <typename F>
void measure(std::string_view name, int size, int repetitions, F operation) {
  std::array<double, 5> ns{};
  for (int i = 0; i < 4; ++i) consume(operation(i));
  for (auto &sample : ns) {
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repetitions; ++i) consume(operation(i));
    sample = std::chrono::duration<double, std::nano>(
                 std::chrono::steady_clock::now() - start).count() / repetitions;
  }
  std::sort(ns.begin(), ns.end());
  std::cout << name << ',' << size << ',' << ns[2] << '\n';
}

template <int Count> void products(int repetitions) {
  poly::polynomial_t<double, Count - 1> a{}, b{};
  for (int i = 0; i < Count; ++i) {
    a[i] = std::sin(0.37 * i + 0.4);
    b[i] = std::cos(0.61 * i + 0.2);
  }
  auto fft = poly::prepare_fft_product<2 * Count - 2>();
  auto run = [&](auto name, auto multiply) {
    auto result = multiply(a, b);
    long double error = 0;
    for (int k = 0; k <= 2 * Count - 2; ++k) {
      long double reference = 0;
      for (int j = std::max(0, k + 1 - Count); j <= std::min(k, Count - 1); ++j)
        reference += static_cast<long double>(a[j]) * b[k - j];
      error = std::max(error, std::abs(reference - result[k]));
    }
    std::cout << "# " << name << ',' << Count << ",max_absolute_error," << error << '\n';
    measure(name, Count, repetitions, [&](int i) {
      a[0] = 0.4 + (i % 13) * 0.001;
      return multiply(a, b);
    });
    a[0] = std::sin(0.4);
  };
  run("direct_product", [](auto const &lhs, auto const &rhs) { return lhs * rhs; });
  run("karatsuba_product", [](auto const &lhs, auto const &rhs) {
    return poly::multiply_karatsuba(lhs, rhs);
  });
  run("fft_product", fft);
}

template <int Count> void interpolation(int repetitions) {
  std::array<double, Count> nodes{}, values{};
  for (int i = 0; i < Count; ++i) {
    nodes[i] = std::cos(std::numbers::pi * i / (Count - 1));
    values[i] = 20. + 2. * nodes[i] + nodes[i] * nodes[i];
  }
  auto grid = poly::prepare_barycentric(nodes);
  auto fixed = poly::preprocess_newton(nodes, values);
  auto point = [](int i) { return -0.7 + (i % 128) * 0.01; };
  measure("barycentric_changing_table", Count, repetitions, [&](int i) {
    values[0] = 23. + (i % 13) * 0.001;
    return grid(values, point(i));
  });
  measure("newton_changing_table", Count, repetitions, [&](int i) {
    values[0] = 23. + (i % 13) * 0.001;
    return poly::preprocess_newton(nodes, values)(point(i));
  });
  measure("newton_fixed_table", Count, repetitions, [&](int i) { return fixed(point(i)); });
}

template <typename P, typename T, std::size_t Count>
auto horner_grid(P const &p, std::array<T, Count> const &nodes) {
  std::array<T, Count> result{};
  for (std::size_t i = 0; i < Count; ++i)
    result[i] = poly::evaluate(poly::horner, p, nodes[i]);
  return result;
}

template <int Count, int Degree = Count - 1> void multipoint(int repetitions) {
  using U = std::uint32_t;
  std::array<U, Count> nodes{};
  poly::polynomial_t<U, Degree> p{};
  for (int i = 0; i < Count; ++i) {
    nodes[i] = U{1103515245} * i + 12345;
  }
  for (int i = 0; i <= Degree; ++i) p[i] = U{2654435761} * (i + 1);
  auto grid = poly::prepare_remainder_tree(nodes);
  std::cout << "# multipoint_nodes," << Count << ",degree," << Degree << '\n';
  if (horner_grid(p, nodes) != grid(p)) std::abort();
  measure("horner_grid_u32", Count, repetitions, [&](int i) {
    p[0] = i + U{13};
    return horner_grid(p, nodes);
  });
  measure("remainder_grid_u32", Count, repetitions, [&](int i) {
    p[0] = i + U{13};
    return grid(p);
  });
}

// The same Reed–Solomon grid encodes many independent byte-message blocks.
template <int Shards> void erasure_encoding(int repetitions) {
  using symbol = poly::prime_field<257>;
  constexpr int data = Shards / 2;
  std::array<symbol, Shards> nodes{};
  for (int i = 0; i < Shards; ++i) nodes[i] = i + 1;
  auto encoder = poly::prepare_remainder_tree(nodes);
  std::array<poly::polynomial_t<symbol, data - 1>, 16> messages{};
  std::uint32_t state = 42;
  for (auto &message : messages) {
    for (auto &c : message) {
      state = state * 1664525u + 1013904223u;
      c = state >> 24;
    }
    auto direct = horner_grid(message, nodes);
    auto tree = encoder(message);
    for (int i = 0; i < Shards; ++i) {
      unsigned reference = 0;
      for (auto c : message)
        reference = (reference * (i + 1) + c.residue()) % 257u;
      if (tree[i].residue() != reference || direct[i].residue() != reference) std::abort();
    }
  }
  std::cout << "# GF(257) shards," << Shards << ",message_symbols," << data << '\n';
  measure("horner_erasure_gf257", Shards, repetitions, [&](int i) {
    return horner_grid(messages[i % messages.size()], nodes);
  });
  measure("remainder_erasure_gf257", Shards, repetitions, [&](int i) {
    return encoder(messages[i % messages.size()]);
  });
}

void floating_grid_error() {
  // Clustered nodes give the root factor large binomial coefficients. The
  // reference x^64 is independently evaluated in long double at each node.
  std::array<double, 64> nodes{};
  for (int i = 0; i < 64; ++i) nodes[i] = 1.0 + (i - 32) / 2048.;
  poly::polynomial_t<double, 64> power{};
  power[0] = 1.;
  // Deliberate diagnostic of the excluded floating algorithm.
  poly::detail::subproduct_tree<double, 64> unstable{nodes};
  std::array<double, 64> values{};
  unstable.collect(power, values.data());
  long double tree_error = 0, horner_error = 0;
  for (int i = 0; i < 64; ++i) {
    auto reference = std::pow(static_cast<long double>(nodes[i]), 64);
    tree_error = std::max(tree_error, std::abs(reference - values[i]));
    horner_error = std::max(horner_error, std::abs(reference - poly::evaluate(poly::horner, power, nodes[i])));
  }
  std::cout << "# clustered_x64_max_abs_error,tree," << tree_error
            << ",horner," << horner_error << '\n';
}

template <int Count> void frequency_frame(int repetitions) {
  poly::polynomial_t<double, Count - 1> samples{};
  for (int i = 0; i < Count; ++i)
    samples[i] = std::cos(0.31 * i) + 0.1 * std::sin(0.27 * i);
  auto direct = poly::prepare_cyclic_points<Count>();
  auto chirp = poly::prepare_chirp_points<Count>();
  auto reference = direct(samples);
  auto result = chirp(samples);
  double max_error = 0;
  for (int k = 0; k < Count; ++k)
    max_error = std::max(max_error, std::abs(reference[k] - result[k]));
  if (!(max_error < 1e-8)) std::abort();
  std::cout << "# chirp_grid," << Count << ",max_absolute_difference," << max_error << '\n';
  auto run = [&](char const *name, auto const &plan) {
    measure(name, Count, repetitions, [&](int i) {
      samples[0] = (i % 13) * 0.001;
      return plan(samples);
    });
  };
  run("direct_frequency_grid", direct);
  run("chirp_frequency_grid", chirp);
}

int main(int argc, char **argv) {
  int scale = argc > 1 ? std::atoi(argv[1]) : 1;
  if (scale < 1 || scale > 1000) return 1;
  std::cout << std::setprecision(7) << "# " << __VERSION__
            << "; median of five; retained plans excluded\ncase,coefficients_or_nodes,ns_per_result\n";
  products<32>(scale * 1000);
  products<128>(scale * 300);
  products<512>(scale * 25);
  products<2048>(scale * 5);
  frequency_frame<96>(scale * 80);
  frequency_frame<257>(scale * 15);
  interpolation<8>(scale * 4000);
  interpolation<32>(scale * 1000);
  multipoint<16>(scale * 3000);
  multipoint<64>(scale * 300);
  multipoint<16, 127>(scale * 250);
  multipoint<128>(scale * 50);
  erasure_encoding<8>(scale * 20000);
  erasure_encoding<128>(scale * 200);
  floating_grid_error();
}
