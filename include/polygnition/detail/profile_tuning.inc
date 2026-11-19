// Checked-in target-profile tuning data.
// benchmark/fit_batch_tuning.py prints patch-ready throughput rows from probes.

template <> struct profile_tuning<target::profile::generic> {
  using table = profile_table<
      floating_throughput_row(32, 0, 8, strategy_category::horner, 0, 8, 4),
      floating_throughput_row(32, 8, 26, strategy_category::dorn, 4, 8, 4),
      floating_throughput_row(32, 26, any_degree, strategy_category::dorn, 6, 8, 4),
      floating_throughput_row(64, 0, 8, strategy_category::horner, 0, 4, 4),
      floating_throughput_row(64, 8, 26, strategy_category::dorn, 4, 4, 4),
      floating_throughput_row(64, 26, any_degree, strategy_category::dorn, 6, 4, 4),
      floating_latency_row(0, 16, strategy_category::horner, 0),
      floating_latency_row(16, 48, strategy_category::dorn, 4),
      floating_latency_row(48, any_degree, strategy_category::dorn, 5),
      complex_latency_row(0, 8, strategy_category::horner, 0),
      complex_latency_row(8, 11, strategy_category::dorn, 2),
      complex_latency_row(11, any_degree, strategy_category::dorn, 4)>;
};

template <> struct profile_tuning<target::profile::x86_intel_coffee_lake> {
  using table = profile_table<
      floating_throughput_row(32, 0, 8, strategy_category::horner, 0, 2, 1),
      floating_throughput_row(32, 8, 16, strategy_category::horner, 0, 2, 4),
      floating_throughput_row(32, 16, 40, strategy_category::dorn, 4, 1, 1),
      floating_throughput_row(32, 40, 64, strategy_category::dorn, 6, 1, 1),
      floating_throughput_row(32, 64, any_degree, strategy_category::dorn, 5, 1, 1),
      floating_throughput_row(64, 0, 16, strategy_category::horner, 0, 1, 1),
      floating_throughput_row(64, 16, 40, strategy_category::dorn, 4, 1, 1),
      floating_throughput_row(64, 40, any_degree, strategy_category::dorn, 6, 1, 1),
      floating_latency_row(0, 5, strategy_category::horner, 0),
      floating_latency_row(5, 13, strategy_category::dorn, 2),
      floating_latency_row(13, 36, strategy_category::dorn, 4),
      floating_latency_row(36, 48, strategy_category::dorn, 6),
      floating_latency_row(48, 56, strategy_category::dorn, 4),
      floating_latency_row(56, 80, strategy_category::dorn, 6),
      floating_latency_row(80, any_degree, strategy_category::dorn, 4),
      complex_latency_row(0, 5, strategy_category::horner, 0),
      complex_latency_row(5, 11, strategy_category::dorn, 2),
      complex_latency_row(11, 28, strategy_category::dorn, 4),
      complex_latency_row(28, any_degree, strategy_category::dorn, 6)>;
};

template <> struct profile_tuning<target::profile::x86_intel_icelake_avx512> {
  using table = profile_table<
      floating_throughput_row(32, 0, 8, strategy_category::horner, 0, 8, 4),
      floating_throughput_row(32, 8, 26, strategy_category::dorn, 4, 8, 4),
      floating_throughput_row(32, 26, any_degree, strategy_category::dorn, 6, 8, 4),
      floating_throughput_row(64, 0, 8, strategy_category::horner, 0, 8, 4),
      floating_throughput_row(64, 8, 26, strategy_category::dorn, 4, 8, 4),
      floating_throughput_row(64, 26, any_degree, strategy_category::dorn, 6, 8, 4),
      floating_latency_row(0, 16, strategy_category::horner, 0),
      floating_latency_row(16, 18, strategy_category::dorn, 2),
      floating_latency_row(18, 64, strategy_category::dorn, 4),
      floating_latency_row(64, any_degree, strategy_category::dorn, 6),
      complex_latency_row(0, 8, strategy_category::horner, 0),
      complex_latency_row(8, 11, strategy_category::dorn, 2),
      complex_latency_row(11, any_degree, strategy_category::dorn, 4)>;
};

template <> struct profile_tuning<target::profile::x86_amd_zen2> {
  using table = profile_table<
      floating_throughput_row(32, 0, 8, strategy_category::horner, 0, 2, 1),
      floating_throughput_row(32, 8, 26, strategy_category::dorn, 4, 8, 8),
      floating_throughput_row(32, 26, 64, strategy_category::dorn, 6, 8, 8),
      floating_throughput_row(32, 64, any_degree, strategy_category::dorn, 6, 8, 1),
      floating_throughput_row(64, 0, 8, strategy_category::horner, 0, 4, 1),
      floating_throughput_row(64, 8, 16, strategy_category::dorn, 4, 4, 4),
      // Higher double degrees await a native-width Zen 2 fit.
      floating_latency_row(0, 16, strategy_category::horner, 0),
      floating_latency_row(16, 48, strategy_category::dorn, 4),
      floating_latency_row(48, any_degree, strategy_category::dorn, 5),
      complex_latency_row(0, 8, strategy_category::horner, 0),
      complex_latency_row(8, 11, strategy_category::dorn, 2),
      complex_latency_row(11, any_degree, strategy_category::dorn, 4)>;
};

template <> struct profile_tuning<target::profile::x86_amd_zen3> {
  using table = profile_table<
      floating_throughput_row(32, 0, 16, strategy_category::horner, 0, 1, 1),
      floating_throughput_row(32, 16, 26, strategy_category::dorn, 2, 1, 1),
      floating_throughput_row(32, 26, 40, strategy_category::dorn, 4, 1, 1),
      floating_throughput_row(32, 40, any_degree, strategy_category::dorn, 6, 1, 1),
      floating_throughput_row(64, 0, 8, strategy_category::horner, 0, 1, 1),
      floating_throughput_row(64, 8, 26, strategy_category::dorn, 2, 1, 1),
      floating_throughput_row(64, 26, 40, strategy_category::dorn, 4, 1, 1),
      floating_throughput_row(64, 40, any_degree, strategy_category::dorn, 6, 1, 1),
      floating_latency_row(0, 3, strategy_category::horner, 0),
      floating_latency_row(3, 11, strategy_category::dorn, 2),
      floating_latency_row(11, 44, strategy_category::dorn, 4),
      floating_latency_row(44, 56, strategy_category::dorn, 5),
      floating_latency_row(56, any_degree, strategy_category::dorn, 6),
      complex_latency_row(0, 3, strategy_category::horner, 0),
      complex_latency_row(3, 7, strategy_category::dorn, 2),
      complex_latency_row(7, 28, strategy_category::dorn, 4),
      complex_latency_row(28, any_degree, strategy_category::dorn, 6)>;
};

template <> struct profile_tuning<target::profile::arm64_generic> {
  using table = profile_table<
      floating_throughput_row(32, 8, 16, strategy_category::dorn, 5, 4, 4),
      floating_throughput_row(32, 16, 40, strategy_category::horner, 0, 4, 2),
      // Other throughput ranges await a native-width Arm64 fit.
      floating_latency_row(0, 16, strategy_category::horner, 0),
      floating_latency_row(16, 48, strategy_category::dorn, 4),
      floating_latency_row(48, any_degree, strategy_category::dorn, 5),
      complex_latency_row(0, 8, strategy_category::horner, 0),
      complex_latency_row(8, 11, strategy_category::dorn, 2),
      complex_latency_row(11, any_degree, strategy_category::dorn, 4)>;
};
