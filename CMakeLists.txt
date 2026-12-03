cmake_minimum_required(VERSION 3.16)
project(news_signal_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native")

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/cpp/include)

add_library(ring_buffer_c SHARED cpp/src/ring_buffer_c_api.cpp)
set_target_properties(ring_buffer_c PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/build)

add_executable(test_ring_buffer cpp/tests/test_ring_buffer.cpp)
target_link_libraries(test_ring_buffer PRIVATE pthread)

add_executable(bench_ring_buffer cpp/src/bench_ring_buffer.cpp)
target_link_libraries(bench_ring_buffer PRIVATE pthread)
