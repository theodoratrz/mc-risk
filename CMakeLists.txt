cmake_minimum_required(VERSION 3.20)
project(mc_risk VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(MCR_BUILD_TESTS "Build unit tests" ON)
option(MCR_BUILD_BENCH "Build benchmarks" ON)
option(MCR_NATIVE "Compile with -march=native" OFF)
option(MCR_SANITIZE "Enable ASan+UBSan (use TSan via MCR_TSAN)" OFF)
option(MCR_TSAN "Enable ThreadSanitizer (exclusive with MCR_SANITIZE)" OFF)
option(MCR_OPENMP "Build the OpenMP backend of mcr::ThreadPool" OFF)
option(MCR_PYTHON "Build the mcrisk Python module (pybind11)" OFF)

include(GNUInstallDirs)

# Header-only core library
add_library(mcr INTERFACE)
add_library(mcr::mcr ALIAS mcr)
target_include_directories(mcr INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                                         $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_compile_features(mcr INTERFACE cxx_std_20)
# Code paths that must give the same bits need every multiply-add to be fused
# or not by the source (math::muladd), not by the compiler per site. See
# mcr/fastmath.hpp.
target_compile_options(mcr INTERFACE -ffp-contract=off)

if(MCR_OPENMP)
  include(cmake/mcrOpenMPHints.cmake)
  if(DEFINED MCR_LIBOMP_FOUND AND NOT MCR_LIBOMP_FOUND)
    message(FATAL_ERROR "MCR_OPENMP with Apple Clang needs libomp: brew install libomp")
  endif()
  find_package(OpenMP REQUIRED COMPONENTS CXX)
  target_link_libraries(mcr INTERFACE OpenMP::OpenMP_CXX)
  target_compile_definitions(mcr INTERFACE MCR_OPENMP)
endif()

add_library(mcr_options INTERFACE)
target_compile_options(mcr_options INTERFACE -Wall -Wextra -Wpedantic -Wshadow -Wconversion)
if(MCR_NATIVE)
  target_compile_options(mcr_options INTERFACE -march=native)
endif()
if(MCR_SANITIZE)
  target_compile_options(mcr_options INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(mcr_options INTERFACE -fsanitize=address,undefined)
elseif(MCR_TSAN)
  target_compile_options(mcr_options INTERFACE -fsanitize=thread -fno-omit-frame-pointer)
  target_link_options(mcr_options INTERFACE -fsanitize=thread)
endif()

add_executable(mcr_cli src/main.cpp)
target_link_libraries(mcr_cli PRIVATE mcr mcr_options)

add_executable(mcr_risk src/mcr_risk.cpp)
target_link_libraries(mcr_risk PRIVATE mcr mcr_options)

add_executable(mcr_calibrate src/mcr_calibrate.cpp)
target_link_libraries(mcr_calibrate PRIVATE mcr mcr_options)

if(MCR_PYTHON)
  # pip install . builds this through scikit-build-core (pyproject.toml), which
  # puts pybind11 on CMAKE_PREFIX_PATH. By hand, ask the interpreter for it.
  find_package(Python 3.9 REQUIRED COMPONENTS Interpreter Development.Module)
  if(NOT pybind11_DIR)
    execute_process(COMMAND ${Python_EXECUTABLE} -m pybind11 --cmakedir
                    OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  endif()
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_core python/src/bindings.cpp)
  target_link_libraries(_core PRIVATE mcr mcr_options)
  if(SKBUILD)
    install(TARGETS _core LIBRARY DESTINATION mcrisk)
  else()
    # Built by hand: put _core next to the package sources so that
    # PYTHONPATH=python finds it.
    set_target_properties(_core PROPERTIES LIBRARY_OUTPUT_DIRECTORY
                          ${CMAKE_CURRENT_SOURCE_DIR}/python/mcrisk)
  endif()
endif()

# Install the headers, the command-line tools and a CMake package, so that
# another project can find_package(mcr) and link mcr::mcr. Not when pip builds
# the Python module, whose wheel holds only that.
if(NOT SKBUILD)
  include(CMakePackageConfigHelpers)
  install(TARGETS mcr EXPORT mcrTargets)
  install(DIRECTORY include/mcr DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  install(TARGETS mcr_risk mcr_calibrate mcr_cli RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  set(MCR_CMAKE_DIR ${CMAKE_INSTALL_LIBDIR}/cmake/mcr)
  install(EXPORT mcrTargets NAMESPACE mcr:: DESTINATION ${MCR_CMAKE_DIR})
  configure_package_config_file(cmake/mcrConfig.cmake.in
                                ${CMAKE_CURRENT_BINARY_DIR}/mcrConfig.cmake
                                INSTALL_DESTINATION ${MCR_CMAKE_DIR})
  write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/mcrConfigVersion.cmake
                                   VERSION ${PROJECT_VERSION} COMPATIBILITY SameMinorVersion
                                   ARCH_INDEPENDENT)
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/mcrConfig.cmake
                ${CMAKE_CURRENT_BINARY_DIR}/mcrConfigVersion.cmake
                cmake/mcrOpenMPHints.cmake
          DESTINATION ${MCR_CMAKE_DIR})
endif()

include(FetchContent)

if(MCR_BUILD_TESTS)
  enable_testing()
  FetchContent_Declare(googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.15.2)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)

  add_executable(mcr_tests
    tests/test_philox.cpp
    tests/test_black_scholes.cpp
    tests/test_moments.cpp
    tests/test_linalg.cpp
    tests/test_multi_gbm.cpp
    tests/test_risk.cpp
    tests/test_thread_pool.cpp
    tests/test_parallel.cpp
    tests/test_fastmath.cpp
    tests/test_golden.cpp
    tests/test_variance_reduction.cpp
    tests/test_importance_sampling.cpp
    tests/test_tail_memory.cpp
    tests/test_shard.cpp
    tests/test_options.cpp
    tests/test_delta_normal.cpp
    tests/test_returns.cpp
    tests/test_openmp.cpp
    tests/test_price_csv.cpp
    tests/test_risk_cli.cpp)
  target_link_libraries(mcr_tests PRIVATE mcr mcr_options GTest::gtest_main)
  # test_risk_cli runs the mcr_risk program
  add_dependencies(mcr_tests mcr_risk)
  target_compile_definitions(mcr_tests PRIVATE MCR_RISK_BIN="$<TARGET_FILE:mcr_risk>")
  target_compile_definitions(mcr_tests PRIVATE MCR_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  include(GoogleTest)
  gtest_discover_tests(mcr_tests)

  # The committed FX snapshot: its checksum, and the example end to end (no network).
  add_test(NAME FxSnapshot.Sha256
           COMMAND ${CMAKE_COMMAND}
                   -DFILE=${CMAKE_CURRENT_SOURCE_DIR}/data/fx/h10_daily_2021-12-01_2026-11-30.csv
                   -DEXPECTED=d80b6983195f0b6a3c8225ed8a1d1ffe653252c25bef52f61f94ff99221424a7
                   -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/check_sha256.cmake)
  add_test(NAME FxSnapshot.CalibrateAndRun
           COMMAND ${CMAKE_COMMAND} -DCALIBRATE=$<TARGET_FILE:mcr_calibrate>
                   -DRISK=$<TARGET_FILE:mcr_risk> -DSRC=${CMAKE_CURRENT_SOURCE_DIR}
                   -DOUT=${CMAKE_CURRENT_BINARY_DIR}
                   -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/fx_example.cmake)
  add_dependencies(mcr_tests mcr_calibrate)
endif()

if(MCR_BUILD_BENCH)
  FetchContent_Declare(benchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG v1.9.1)
  set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
  set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
  set(BENCHMARK_INSTALL_DOCS OFF CACHE BOOL "" FORCE)
  set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(benchmark)

  add_executable(mcr_bench bench/bench_main.cpp)
  target_link_libraries(mcr_bench PRIVATE mcr benchmark::benchmark benchmark::benchmark_main)

  add_executable(mcr_tail_memory bench/tail_memory.cpp)
  target_link_libraries(mcr_tail_memory PRIVATE mcr mcr_options)

  add_executable(mcr_scaling bench/scaling.cpp)
  target_link_libraries(mcr_scaling PRIVATE mcr mcr_options)

  add_executable(mcr_studies bench/studies.cpp)
  target_link_libraries(mcr_studies PRIVATE mcr mcr_options)
endif()
