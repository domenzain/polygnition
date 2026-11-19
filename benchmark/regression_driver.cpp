#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iterator>

extern "C" double baseline_run(int, std::uint64_t, double);
extern "C" double proposal_run(int, std::uint64_t, double);

namespace {
struct description {
  char const *name;
  std::uint64_t quantum;
};
constexpr description cases[]{
#define PG_CASE(name, quantum, ...) {#name, quantum},
#ifndef PG_CASES_FILE
#define PG_CASES_FILE "regression_cases.inc"
#endif
#include PG_CASES_FILE
#undef PG_CASE
};
struct measurement {
  double nanoseconds;
  double checksum;
};
measurement measure(auto run, int index, std::uint64_t count, double seed) {
  auto const start = std::chrono::steady_clock::now();
  double const checksum = run(index, count, seed);
  auto const stop = std::chrono::steady_clock::now();
  return {std::chrono::duration<double, std::nano>(stop - start).count(),
          checksum};
}
} // namespace

int main(int argc, char **argv) {
  int const samples = argc > 1 ? std::atoi(argv[1]) : 31;
  double const target_ms = argc > 2 ? std::atof(argv[2]) : 5.0;
  int const only_case = argc > 3 ? std::atoi(argv[3]) : -1;
  if (samples < 3 || target_ms <= 0)
    return 2;
  std::puts("case,sample,iterations,baseline_ns,proposal_ns,ratio,baseline_"
            "checksum,proposal_checksum");
#ifndef PG_MEASUREMENT_GROUP
#define PG_MEASUREMENT_GROUP 1
#endif
  constexpr int case_count = static_cast<int>(std::size(cases));
  constexpr int group_size = PG_MEASUREMENT_GROUP;
  static_assert(group_size > 0);
  std::uint64_t counts[case_count]{};
  for (int first = 0; first < case_count; first += group_size) {
    int const group_count = std::min(group_size, case_count - first);
    for (int index = first; index < first + group_count; ++index) {
      if (only_case >= 0 && index != only_case)
        continue;
      auto const quantum = cases[index].quantum;
      auto count = quantum * ((32768 + quantum - 1) / quantum);
      (void)baseline_run(index, count, 0.123);
      (void)proposal_run(index, count, 0.123);
      auto const warm = measure(baseline_run, index, count, 0.123);
      auto const scaled = static_cast<std::uint64_t>(
          count * target_ms * 1e6 / std::max(1.0, warm.nanoseconds));
      count = std::clamp<std::uint64_t>(
          quantum * ((scaled + quantum - 1) / quantum), quantum, 100'000'000);
      counts[index] = count - count % quantum;
    }
    for (int sample = 0; sample < samples; ++sample) {
      // Calibration groups rotate the strategies at each degree. This
      // balances clock changes across candidates as well as across revisions.
      for (int offset = 0; offset < group_count; ++offset) {
        int const index = first + (sample + offset) % group_count;
        if (only_case >= 0 && index != only_case)
          continue;
        auto const count = counts[index];
        double const seed = 0.123 + (sample % 7) * 0.0001;
        measurement baseline{}, proposal{};
        int const order = (sample + offset) % 4;
        if (order == 0 || order == 3) {
          baseline = measure(baseline_run, index, count, seed);
          proposal = measure(proposal_run, index, count, seed);
        } else {
          proposal = measure(proposal_run, index, count, seed);
          baseline = measure(baseline_run, index, count, seed);
        }
        double const scale = std::max(
            {1.0, std::abs(baseline.checksum), std::abs(proposal.checksum)});
        if (!std::isfinite(baseline.checksum) ||
            !std::isfinite(proposal.checksum) ||
            std::abs(baseline.checksum - proposal.checksum) > scale * 1e-5) {
          std::fprintf(stderr, "checksum mismatch: %s %.17g %.17g\n",
                       cases[index].name, baseline.checksum, proposal.checksum);
          return 1;
        }
        std::printf("%s,%d,%llu,%.9f,%.9f,%.9f,%.17g,%.17g\n",
                    cases[index].name, sample,
                    static_cast<unsigned long long>(count),
                    baseline.nanoseconds / count, proposal.nanoseconds / count,
                    proposal.nanoseconds / baseline.nanoseconds,
                    baseline.checksum, proposal.checksum);
      }
    }
    std::fflush(stdout);
  }
}
