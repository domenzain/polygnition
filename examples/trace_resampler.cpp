#include <polygnition/barycentric.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

// Double the sample rate of one column in a uniformly spaced numeric CSV trace.
// Usage: polygnition_trace_resampler signal.csv noisy > half_samples.csv
int main(int argc, char **argv) {
  if (argc != 3) {
    std::cerr << "usage: polygnition_trace_resampler trace.csv column\n";
    return 1;
  }
  std::ifstream file(argv[1]);
  std::string line, cell;
  if (!std::getline(file, line)) return 1;
  std::istringstream header(line);
  std::vector<std::string> columns;
  while (std::getline(header, cell, ',')) columns.push_back(cell);
  auto selected = std::find(columns.begin(), columns.end(), argv[2]);
  if (columns.empty() || columns.front() != "sample" || selected == columns.end()) return 1;
  auto column = static_cast<std::size_t>(selected - columns.begin());

  std::vector<double> samples;
  while (std::getline(file, line)) {
    std::istringstream row(line);
    for (std::size_t i = 0; i <= column; ++i) {
      if (!std::getline(row, cell, ',')) return 1;
      if (i == 0 || i == column) {
        std::istringstream field(cell);
        double value;
        if (!(field >> value) || !std::isfinite(value) || !(field >> std::ws).eof()) return 1;
        if (i == 0 && value != static_cast<double>(samples.size())) return 1;
        if (i == column) samples.push_back(value);
      }
    }
  }
  if (samples.size() < 4) {
    std::cerr << "cubic resampling needs four consecutive samples starting at index zero\n";
    return 1;
  }
  constexpr auto grid = polygnition::polynomial::prepare_barycentric(std::array{0., 1., 2., 3.});
  std::cout << "sample," << argv[2] << '\n' << std::setprecision(17);
  for (std::size_t i = 0; i < samples.size(); ++i) {
    // Preserve every original observation. Only interpolate the added half-ticks.
    std::cout << i << ',' << samples[i] << '\n';
    if (i + 1 == samples.size()) break;
    // At the two boundaries use the nearest four samples inside the capture.
    auto start = std::min(i == 0 ? 0 : i - 1, samples.size() - 4);
    std::array<double, 4> window;
    std::copy_n(samples.begin() + start, window.size(), window.begin());
    auto midpoint = grid(window, static_cast<double>(i - start) + 0.5);
    std::cout << i << ".5," << midpoint << '\n';
  }
}
