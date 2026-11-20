option(POLYGNITION_FETCH_GOOGLE_BENCHMARK
       "Fetch Google Benchmark when benchmark::benchmark is not available" OFF)
option(POLYGNITION_FULL_BATCH_THROUGHPUT_SWEEP
       "Instantiate the full explicit lane/unroll batch calibration sweep" OFF)

function(polygnition_add_benchmark target)
  add_executable(${target} ${target}.cpp)
  target_link_libraries(${target} PRIVATE polygnition::dev ${ARGN})
  target_compile_options(${target} PRIVATE -O3)
  if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND
      CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
    target_compile_options(${target} PRIVATE -march=native)
  endif()
endfunction()

polygnition_add_benchmark(algorithm_selection_probe)
polygnition_add_benchmark(batch_throughput_probe)
polygnition_add_benchmark(composition_probe)
polygnition_add_benchmark(option_stress_probe)
polygnition_add_benchmark(taocp_strategy_probe)
polygnition_add_benchmark(series_residue_probe)
polygnition_add_benchmark(exact_algebra_probe)
polygnition_add_benchmark(dense_workloads_probe)
set_target_properties(dense_workloads_probe PROPERTIES EXCLUDE_FROM_ALL TRUE)
polygnition_add_benchmark(toolbox_landscape)
polygnition_add_benchmark(toolbox_accuracy)
polygnition_add_benchmark(toolbox_grading)
polygnition_add_benchmark(cyclic_points_probe)
# The atlas has a large template matrix; build its generators explicitly.
set_target_properties(toolbox_landscape toolbox_accuracy toolbox_grading cyclic_points_probe
                      PROPERTIES EXCLUDE_FROM_ALL TRUE)

if (POLYGNITION_FULL_BATCH_THROUGHPUT_SWEEP)
  target_compile_definitions(batch_throughput_probe PRIVATE
    POLYGNITION_FULL_BATCH_THROUGHPUT_SWEEP=1
  )
endif()

if (NOT TARGET benchmark::benchmark AND POLYGNITION_FETCH_GOOGLE_BENCHMARK)
  set(BENCHMARK_ENABLE_TESTING off)
  include(FetchContent)
  FetchContent_Declare(googlebenchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG origin/main
  )
  FetchContent_MakeAvailable(googlebenchmark)
endif()

if (TARGET benchmark::benchmark)
  polygnition_add_benchmark(real_coeff_complex_point benchmark::benchmark_main)
  polygnition_add_benchmark(real_coeff_real_point benchmark::benchmark_main)
else()
  message(STATUS
          "Google Benchmark targets skipped; set "
          "POLYGNITION_FETCH_GOOGLE_BENCHMARK=ON or provide "
          "benchmark::benchmark to build them")
endif()
