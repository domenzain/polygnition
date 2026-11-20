#include <polygnition/multipoint.hpp>
#include <polygnition/prime_field.hpp>
#include <array>
#include <charconv>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace poly = polygnition::polynomial;
namespace {
using symbol = poly::prime_field<257>;
using stripe = std::array<symbol, 4>;
using shards = std::array<symbol, 8>;
constexpr shards locations{1, 2, 3, 4, 5, 6, 7, 8};
constexpr auto encoder = poly::prepare_remainder_tree(locations);

constexpr shards encode(stripe const &coefficients) {
  return encoder(poly::polynomial_t<symbol, 3>{coefficients});
}
// A known codeword, with the highest-degree coefficient first.
static_assert(encode({'D', 'A', 'T', 'A'}) ==
              shards{25, 9, 168, 139, 73, 121, 177, 135});

auto recovery_weights(stripe const &survivors) {
  std::array<stripe, 8> weights{};
  for (std::size_t i = 0; i < survivors.size(); ++i) {
    symbol denominator{1};
    for (std::size_t j = 0; j < survivors.size(); ++j)
      if (j != i) denominator = denominator * (survivors[i] - survivors[j]);
    if (denominator == symbol{})
      throw std::invalid_argument("surviving columns must be distinct");
    auto const inverse = symbol{1} / denominator;
    for (std::size_t target = 0; target < locations.size(); ++target) {
      auto weight = inverse;
      for (std::size_t j = 0; j < survivors.size(); ++j)
        if (j != i) weight = weight * (locations[target] - survivors[j]);
      weights[target][i] = weight;
    }
  }
  return weights;
}

int integer(std::string_view text, int low, int high) {
  int n{};
  auto const end = text.data() + text.size();
  auto const [next, error] = std::from_chars(text.data(), end, n);
  if (error != std::errc{} || next != end || n < low || n > high)
    throw std::invalid_argument("expected an integer from " + std::to_string(low)
                                + " through " + std::to_string(high));
  return n;
}

template <typename Transform> void transform_rows(Transform transform) {
  std::string line;
  while (std::getline(std::cin, line)) {
    std::istringstream input(line);
    stripe values{};
    std::string token;
    for (auto &value : values) {
      if (!(input >> token)) throw std::invalid_argument("a stripe needs four symbols");
      value = integer(token, 0, 256);
    }
    if (input >> token) throw std::invalid_argument("more than four symbols in a stripe");
    auto const output = transform(values);
    for (std::size_t i = 0; i < output.size(); ++i)
      std::cout << (i ? " " : "") << output[i].residue();
    std::cout << '\n';
  }
  if (std::cin.bad() || !std::cout.flush())
    throw std::runtime_error("stripe stream failed");
}
} // namespace

// encode: read four cubic coefficients per row, highest degree first.
// recover I J K L: read four surviving symbols in the specified one-based
// column order. Each output row contains all eight symbols, columns 1 to 8.
int main(int argc, char **argv) try {
  if (argc == 2 && std::string_view(argv[1]) == "encode") {
    transform_rows(encode);
  } else if (argc == 6 && std::string_view(argv[1]) == "recover") {
    stripe survivors{};
    for (std::size_t i = 0; i < survivors.size(); ++i)
      survivors[i] = integer(argv[i + 2], 1, 8);
    auto const weights = recovery_weights(survivors);
    transform_rows([&](stripe const &values) {
      shards output{};
      for (std::size_t target = 0; target < output.size(); ++target)
        for (std::size_t i = 0; i < values.size(); ++i)
          output[target] = output[target] + values[i] * weights[target][i];
      return output;
    });
  } else {
    std::cerr << "usage: polygnition_erasure_shards encode | recover I J K L\n"
                 "read four symbols (0..256) per line. Surviving columns are numbered 1..8.\n";
    return 2;
  }
  return 0;
} catch (std::exception const &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
