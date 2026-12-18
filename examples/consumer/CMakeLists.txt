# A project that uses an installed mc-risk:
#   cmake -S examples/consumer -B build-consumer -DCMAKE_PREFIX_PATH=<install prefix>
cmake_minimum_required(VERSION 3.20)
project(mcr_consumer LANGUAGES CXX)
find_package(mcr 0.1 REQUIRED)
add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE mcr::mcr)
