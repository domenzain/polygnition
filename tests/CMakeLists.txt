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
    Boost::ut
  )
  add_test(NAME ${name} COMMAND ${name})
endfunction()

polygnition_add_test(test_polynomial_api)
