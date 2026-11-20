function(polygnition_add_example name)
  add_executable(polygnition_${name} ${name}.cpp)
  target_link_libraries(polygnition_${name} PRIVATE polygnition::polygnition)
  if (ENABLE_TESTING)
    add_test(NAME example_${name} COMMAND polygnition_${name} ${ARGN})
  endif()
endfunction()

polygnition_add_example(camera_pipeline)
polygnition_add_example(chebyshev_showcase)
polygnition_add_example(composition_showcase)
polygnition_add_example(option_stress)
polygnition_add_example(sensor_filter)
polygnition_add_example(exact_calibration)
polygnition_add_example(trace_resampler "${PROJECT_SOURCE_DIR}/docs/toolbox/data/applied/signal.csv" noisy)

if (ENABLE_TESTING)
  set_tests_properties(example_trace_resampler PROPERTIES
    PASS_REGULAR_EXPRESSION "0[.]5,0[.]14758888792623")
endif()

add_executable(polygnition_erasure_shards erasure_shards.cpp)
target_link_libraries(polygnition_erasure_shards PRIVATE polygnition::polygnition)
if (ENABLE_TESTING)
  add_test(NAME example_erasure_shards COMMAND ${CMAKE_COMMAND}
    -DPROGRAM=$<TARGET_FILE:polygnition_erasure_shards>
    -P ${PROJECT_SOURCE_DIR}/tests/check_erasure_shards.cmake)
endif()
polygnition_add_example(cascaded_fir)
polygnition_add_example(sensor_spectrum "${PROJECT_SOURCE_DIR}/docs/toolbox/data/applied/signal.csv")
