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
option(MCR_CUDA "Build the CUDA backend, mcr_cuda (needs nvcc)" OFF)

# Header-only core library
add_library(mcr INTERFACE)
add_library(mcr::mcr ALIAS mcr)
target_include_directories(mcr INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(mcr INTERFACE cxx_std_20)
# Code paths that must give the same bits need every multiply-add to be fused
# or not by the source (math::muladd), not by the compiler per site. See
# mcr/fastmath.hpp. (nvcc spells it -fmad=false; see the CUDA backend below.)
target_compile_options(mcr INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)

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

# CUDA backend (mcr/cuda.hpp): the kernels in one static library. They must
# round like the host code they are tested against, so the build detects
# whether the host compiler's math::muladd fuses (with this build's flags) and
# compiles the kernels to match; the library also checks it at run time.
if(MCR_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    # V100, T4, A100, RTX 30, RTX 40 / L4, H100. Override for one GPU, e.g.
    # -DCMAKE_CUDA_ARCHITECTURES=90.
    set(CMAKE_CUDA_ARCHITECTURES 70 75 80 86 89 90)
  endif()
  enable_language(CUDA)
  include(CheckCXXSourceCompiles)
  set(CMAKE_REQUIRED_INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/include)
  if(MCR_NATIVE)
    set(CMAKE_REQUIRED_FLAGS -march=native)
  endif()
  check_cxx_source_compiles([=[
    #include "mcr/fastmath.hpp"
    static_assert(mcr::math::kFusedMulAdd);
    int main() { return 0; }
  ]=] MCR_HOST_FUSED_MULADD)
  unset(CMAKE_REQUIRED_FLAGS)
  unset(CMAKE_REQUIRED_INCLUDES)
  if(MCR_HOST_FUSED_MULADD)
    set(MCR_CUDA_FUSED 1)
  else()
    set(MCR_CUDA_FUSED 0)
  endif()

  add_library(mcr_cuda STATIC src/cuda/mcr_cuda.cu)
  target_link_libraries(mcr_cuda PUBLIC mcr)
  target_compile_features(mcr_cuda PUBLIC cuda_std_20)
  target_compile_definitions(mcr_cuda PUBLIC MCR_HAVE_CUDA
                                      PRIVATE MCR_FUSED_MULADD=${MCR_CUDA_FUSED})
  target_compile_options(mcr_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-fmad=false --expt-relaxed-constexpr --extended-lambda
                                -Xcompiler=-ffp-contract=off>)
endif()

add_executable(mcr_risk src/mcr_risk.cpp)
target_link_libraries(mcr_risk PRIVATE mcr mcr_options)
if(MCR_CUDA)
  target_link_libraries(mcr_risk PRIVATE mcr_cuda)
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
    tests/test_gpu_engine.cpp
    tests/test_risk_cli.cpp)
  target_link_libraries(mcr_tests PRIVATE mcr mcr_options GTest::gtest_main)
  # test_risk_cli runs the mcr_risk program
  add_dependencies(mcr_tests mcr_risk)
  target_compile_definitions(mcr_tests PRIVATE MCR_RISK_BIN="$<TARGET_FILE:mcr_risk>")
  if(MCR_CUDA)
    target_compile_definitions(mcr_tests PRIVATE MCR_RISK_HAS_CUDA)
  endif()
  include(GoogleTest)
  gtest_discover_tests(mcr_tests)

  if(MCR_CUDA)
    # Compares the GPU with the CPU bit for bit; skips without a CUDA device.
    add_executable(mcr_cuda_tests tests/cuda/test_cuda.cpp)
    target_link_libraries(mcr_cuda_tests PRIVATE mcr_cuda mcr_options GTest::gtest_main)
    add_dependencies(mcr_cuda_tests mcr_risk)
    target_compile_definitions(mcr_cuda_tests PRIVATE MCR_RISK_BIN="$<TARGET_FILE:mcr_risk>")
    gtest_discover_tests(mcr_cuda_tests DISCOVERY_MODE PRE_TEST)
  endif()
endif()

if(MCR_BUILD_BENCH)
  FetchContent_Declare(benchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG v1.9.1)
  set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
  set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
  set(BENCHMARK_INSTALL_DOCS OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(benchmark)

  add_executable(mcr_bench bench/bench_main.cpp)
  target_link_libraries(mcr_bench PRIVATE mcr benchmark::benchmark benchmark::benchmark_main)

  add_executable(mcr_tail_memory bench/tail_memory.cpp)
  target_link_libraries(mcr_tail_memory PRIVATE mcr mcr_options)

  if(MCR_CUDA)
    add_executable(mcr_cuda_bench bench/cuda_bench.cpp)
    target_link_libraries(mcr_cuda_bench PRIVATE mcr_cuda mcr_options)
  endif()
endif()
