add_executable(polygnition_camera_pipeline camera_pipeline.cpp)
target_link_libraries(polygnition_camera_pipeline PRIVATE polygnition::polygnition)

add_executable(polygnition_chebyshev_showcase chebyshev_showcase.cpp)
target_link_libraries(polygnition_chebyshev_showcase PRIVATE polygnition::polygnition)

if (ENABLE_TESTING)
  add_test(NAME example_camera_pipeline COMMAND polygnition_camera_pipeline)
  add_test(NAME example_chebyshev_showcase COMMAND polygnition_chebyshev_showcase)
endif()

add_executable(polygnition_composition_showcase composition_showcase.cpp)
target_link_libraries(polygnition_composition_showcase PRIVATE polygnition::polygnition)
if (ENABLE_TESTING)
  add_test(NAME example_composition_showcase COMMAND polygnition_composition_showcase)
endif()

add_executable(polygnition_option_stress option_stress.cpp)
target_link_libraries(polygnition_option_stress PRIVATE polygnition::polygnition)
if (ENABLE_TESTING)
  add_test(NAME example_option_stress COMMAND polygnition_option_stress)
endif()

add_executable(polygnition_sensor_filter sensor_filter.cpp)
target_link_libraries(polygnition_sensor_filter PRIVATE polygnition::polygnition)
if (ENABLE_TESTING)
  add_test(NAME example_sensor_filter COMMAND polygnition_sensor_filter)
endif()
