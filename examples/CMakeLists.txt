add_executable(polygnition_camera_pipeline camera_pipeline.cpp)
target_link_libraries(polygnition_camera_pipeline PRIVATE polygnition::polygnition)

if (ENABLE_TESTING)
  add_test(NAME example_camera_pipeline COMMAND polygnition_camera_pipeline)
endif()
