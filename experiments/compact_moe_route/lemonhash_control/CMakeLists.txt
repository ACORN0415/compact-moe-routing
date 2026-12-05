cmake_minimum_required(VERSION 3.25)
project(MoELeMonHash LANGUAGES C CXX)

set(LEMONHASH_SOURCE "" CACHE PATH "Local checkout of the official LeMonHash implementation")
add_subdirectory("${LEMONHASH_SOURCE}" lemonhash EXCLUDE_FROM_ALL)
add_executable(moe_lemonhash bench.cpp)
target_link_libraries(moe_lemonhash PRIVATE LeMonHash::lemonhash)
target_compile_options(moe_lemonhash PRIVATE -march=native)
