option(POLYGNITION_FETCH_GOOGLE_BENCHMARK
       "Fetch Google Benchmark when benchmark::benchmark is not available" OFF)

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
