cmake_minimum_required(VERSION 3.26)
project(polygnition VERSION 0.1.0 LANGUAGES CXX)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(ENABLE_TESTING "Build tests" OFF)
option(BENCHMARK "Build benchmarks" OFF)
option(POLYGNITION_BUILD_EXAMPLES "Build examples" ${PROJECT_IS_TOP_LEVEL})
set(POLYGNITION_TARGET_PROFILE "" CACHE STRING
    "Target tuning profile (0..5); empty selects the library default")
set_property(CACHE POLYGNITION_TARGET_PROFILE PROPERTY STRINGS 0 1 2 3 4 5)
if(NOT "${POLYGNITION_TARGET_PROFILE}" STREQUAL "" AND
   NOT "${POLYGNITION_TARGET_PROFILE}" MATCHES "^[0-5]$")
  message(FATAL_ERROR
          "POLYGNITION_TARGET_PROFILE must be empty or an integer from 0 to 5")
endif()

add_library(${PROJECT_NAME} INTERFACE)
add_library(${PROJECT_NAME}::${PROJECT_NAME} ALIAS ${PROJECT_NAME})
target_include_directories(${PROJECT_NAME} INTERFACE include)
target_compile_features(${PROJECT_NAME} INTERFACE cxx_std_23)
if(NOT "${POLYGNITION_TARGET_PROFILE}" STREQUAL "")
  target_compile_definitions(${PROJECT_NAME} INTERFACE
    POLYGNITION_TARGET_PROFILE=${POLYGNITION_TARGET_PROFILE}
  )
endif()

if (ENABLE_TESTING OR BENCHMARK)
  add_library(${PROJECT_NAME}_dev INTERFACE)
  add_library(${PROJECT_NAME}::dev ALIAS ${PROJECT_NAME}_dev)
  target_include_directories(${PROJECT_NAME}_dev INTERFACE internal)
  target_link_libraries(${PROJECT_NAME}_dev INTERFACE
    ${PROJECT_NAME}::${PROJECT_NAME}
  )
endif()

if (ENABLE_TESTING)
  enable_testing()
  add_subdirectory(tests)
endif()

if (POLYGNITION_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()

if (BENCHMARK)
  add_subdirectory(benchmark)
endif()
