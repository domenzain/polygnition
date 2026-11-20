#include "polygnition/chirp.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

namespace poly = polygnition::polynomial;

// Compare noise before and after the FIR on its actual 96-sample record.
// Keeping the record length preserves the physical frequencies of its bins.
int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: sensor_spectrum signal.csv\n";
    return 2;
  }
  std::ifstream input(argv[1]);
  std::string line;
  if (!std::getline(input, line) || line != "sample,clean,noisy,filtered,ideal_delayed") {
    std::cerr << "expected a sensor-filter trace with clean and delayed references\n";
    return 2;
  }
  constexpr int count = 96;
  poly::polynomial_t<double, count - 1> before{}, after{};
  for (int i = 0; i < count; ++i) {
    if (!std::getline(input, line)) return 2;
    std::replace(line.begin(), line.end(), ',', ' ');
    std::istringstream row(line);
    int sample;
    double clean, noisy, filtered, delayed;
    if (!(row >> sample >> clean >> noisy >> filtered >> delayed) || sample != i)
      return 2;
    // Sample i is the coefficient of z^i, regardless of storage order.
    before[count - 1 - i] = noisy - clean;
    after[count - 1 - i] = filtered - delayed;
  }
  auto grid = poly::prepare_chirp_points<count>();
  auto input_noise = grid(before);
  auto output_noise = grid(after);
  std::cout << "cycles_per_sample,input_noise_power,output_noise_power\n";
  for (int k = 0; k <= count / 2; ++k) {
    double scale = (k == 0 || k == count / 2 ? 1. : 2.) / (count * count);
    std::cout << double(k) / count << ',' << scale * std::norm(input_noise[k])
              << ',' << scale * std::norm(output_noise[k]) << '\n';
  }
  return !std::cout;
}
