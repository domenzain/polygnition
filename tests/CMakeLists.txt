include(FetchContent)

set(POLYGNITION_UT_REPOSITORY "https://github.com/boost-ext/ut.git"
    CACHE STRING "Boost.UT repository used by FetchContent")
set(POLYGNITION_UT_TAG "origin/master"
    CACHE STRING "Boost.UT branch used by FetchContent")

FetchContent_Declare(
  ut
  GIT_REPOSITORY ${POLYGNITION_UT_REPOSITORY}
  GIT_TAG ${POLYGNITION_UT_TAG}
  GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(ut)

function(polygnition_add_test name)
  if (NOT ARGN)
    set(ARGN ${name}.cpp)
  endif()
  add_executable(${name} ${ARGN})
  if (APPLE AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    # Boost.UT guards constructor-priority setup only through this platform macro;
    # GCC on Darwin rejects constructor priorities as well.
    target_compile_definitions(${name} PRIVATE __EMSCRIPTEN__)
  endif()
  target_link_libraries(${name} PRIVATE
    polygnition::polygnition
    polygnition::dev
    Boost::ut
  )
  add_test(NAME ${name} COMMAND ${name})
endfunction()

polygnition_add_test(test_polynomial_api)
polygnition_add_test(test_polynomial_arithmetic)
polygnition_add_test(test_evaluation)
polygnition_add_test(test_embedding)
polygnition_add_test(test_taylor_division)
polygnition_add_test(test_modulo)
polygnition_add_test(test_formal_series)
polygnition_add_test(test_exact)
polygnition_add_test(test_barycentric_nodes)
polygnition_add_test(test_multipoint_tree)
polygnition_add_test(test_dense_products)
polygnition_add_test(test_fft_product)
polygnition_add_test(test_chirp)
polygnition_add_test(test_readme_examples)
polygnition_add_test(test_prepared)
polygnition_add_test(test_knuth_eve)
polygnition_add_test(test_newton)
polygnition_add_test(test_structured)
polygnition_add_test(test_cyclic)
polygnition_add_test(test_cyclic_optimized)
# Exercise the optimized aggregate/complex code used by cyclic evaluation.
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(test_cyclic PRIVATE -O3)
  target_compile_options(test_cyclic_optimized PRIVATE -O3)
  if (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
    target_compile_options(test_cyclic PRIVATE -march=native)
    target_compile_options(test_cyclic_optimized PRIVATE -march=native)
  endif()
endif()
polygnition_add_test(test_knuth_domains)
polygnition_add_test(test_batch_aliasing)
polygnition_add_test(test_geometric_sum)
polygnition_add_test(test_accuracy_contracts)
polygnition_add_test(test_algorithm_selection)
polygnition_add_test(test_taylor_series)
polygnition_add_test(test_composition)
polygnition_add_test(test_header_inclusion)
polygnition_add_test(test_strategy_property_grid)

polygnition_add_test(test_header_split
  test_header_split_poly_only.cpp
  test_header_split_knuth_eve.cpp
)

find_package(Python3 COMPONENTS Interpreter)
if (Python3_Interpreter_FOUND AND Python3_VERSION VERSION_GREATER_EQUAL "3.9")
  add_executable(exact_reference_driver exact_reference_driver.cpp)
  target_link_libraries(exact_reference_driver PRIVATE polygnition::polygnition)
  add_test(NAME test_exact_reference COMMAND ${Python3_EXECUTABLE}
           ${CMAKE_CURRENT_SOURCE_DIR}/check_exact_algebra.py
           $<TARGET_FILE:exact_reference_driver>)
endif()
if (Python3_Interpreter_FOUND)
  add_test(
    NAME test_batch_tuning_fit
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/check_batch_tuning_fit.py
            --script ${PROJECT_SOURCE_DIR}/benchmark/fit_batch_tuning.py
  )
endif()

if (Python3_Interpreter_FOUND)
  add_test(
    NAME test_latency_tuning_fit
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_latency_tuning_fit.py
            ${PROJECT_SOURCE_DIR}/benchmark/fit_latency_tuning.py
  )
endif()

if (Python3_Interpreter_FOUND AND
    CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND
    CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
  add_test(
    NAME test_codegen_contracts
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/check_codegen_contracts.py
            --cxx ${CMAKE_CXX_COMPILER}
            --source ${CMAKE_CURRENT_SOURCE_DIR}/codegen_contract.cpp
            --bridge-target ${CMAKE_CURRENT_SOURCE_DIR}/codegen_bridge_target.cpp
            --include ${PROJECT_SOURCE_DIR}/include
            --build-dir ${CMAKE_CURRENT_BINARY_DIR}/codegen
  )
endif()
