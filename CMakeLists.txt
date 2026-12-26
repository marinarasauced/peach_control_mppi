cmake_minimum_required(VERSION 3.28)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()
project(peach_control_mppi LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(GNUInstallDirs)

find_package(peach_random REQUIRED)

add_library(peach_control_mppi INTERFACE)
add_library(peach_control_mppi::peach_control_mppi ALIAS peach_control_mppi)

target_include_directories(peach_control_mppi INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(peach_control_mppi INTERFACE peach_random::peach_random)
target_compile_features(peach_control_mppi INTERFACE cxx_std_20 cuda_std_20)

install(TARGETS peach_control_mppi
  EXPORT peach_control_mppiTargets
)
install(DIRECTORY include/
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(EXPORT peach_control_mppiTargets
  FILE peach_control_mppiTargets.cmake
  NAMESPACE peach_control_mppi::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/peach_control_mppi
)
file(CONFIGURE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/peach_control_mppiConfig.cmake CONTENT [[
include(CMakeFindDependencyMacro)
find_dependency(peach_random)
include("${CMAKE_CURRENT_LIST_DIR}/peach_control_mppiTargets.cmake")
]] @ONLY)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/peach_control_mppiConfig.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/peach_control_mppi
)

include(CTest)
if(BUILD_TESTING)
  find_package(GTest REQUIRED)

  add_executable(peach_control_mppi_tests
    tests/config.cu
    tests/cost.cu
    tests/dynamics.cu
    tests/rollout.cu
    tests/status.cu

    tests/controllers/baseline/mppi.cu
    tests/controllers/controller.cu
    tests/controllers/engine.cu
    tests/controllers/kernels.cu
    tests/controllers/rollout_kernels.cu

    tests/cuda/graph.cu
    tests/cuda/memory.cu
    tests/cuda/reductions.cu

    tests/runtime/anchored.cu
    tests/runtime/commander.cu
    tests/runtime/delay.cu
    tests/runtime/parameters.cu
    tests/runtime/planner.cu
    tests/runtime/seqlock.cu
    tests/runtime/task.cu

    tests/sampling/control_cost.cu
    tests/sampling/covariance.cu
    tests/sampling/noise.cu
    tests/sampling/noise_correlation.cu
    tests/sampling/noise_key.cu

    tests/trajectory/knots.cu
    tests/trajectory/plan.cu
    tests/trajectory/spline.cu

    tests/update/update.cu
    tests/update/weighting.cu
  )
  target_include_directories(peach_control_mppi_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  target_link_libraries(peach_control_mppi_tests PRIVATE peach_control_mppi::peach_control_mppi GTest::gtest_main)

  include(GoogleTest)
  gtest_discover_tests(peach_control_mppi_tests)
endif()
