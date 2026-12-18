# Apple Clang ships no OpenMP runtime, and Homebrew's libomp is keg-only, so
# FindOpenMP cannot see it unaided. Point FindOpenMP there (brew install
# libomp). GCC and LLVM Clang on Linux need none of this. Used by the build
# and by the installed mcrConfig.cmake; sets MCR_LIBOMP_FOUND for AppleClang.
if(CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang" AND NOT OpenMP_CXX_FLAGS)
  set(MCR_LIBOMP_FOUND FALSE)
  find_program(MCR_BREW brew)
  if(MCR_BREW)
    execute_process(COMMAND ${MCR_BREW} --prefix libomp OUTPUT_VARIABLE MCR_LIBOMP_PREFIX
                    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  endif()
  if(MCR_LIBOMP_PREFIX AND EXISTS "${MCR_LIBOMP_PREFIX}/include/omp.h")
    set(OpenMP_CXX_FLAGS "-Xclang -fopenmp -I${MCR_LIBOMP_PREFIX}/include" CACHE STRING "")
    set(OpenMP_CXX_LIB_NAMES omp CACHE STRING "")
    set(OpenMP_omp_LIBRARY "${MCR_LIBOMP_PREFIX}/lib/libomp.dylib" CACHE FILEPATH "")
    set(MCR_LIBOMP_FOUND TRUE)
  endif()
endif()
