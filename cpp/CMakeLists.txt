cmake_minimum_required(VERSION 3.14)
project(acc_lead_tracker CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra -Wpedantic)

add_library(lead_tracker src/lead_tracker.cpp)
target_include_directories(lead_tracker PUBLIC include)

add_executable(test_against_python test/test_against_python.cpp)
target_link_libraries(test_against_python PRIVATE lead_tracker)

enable_testing()
add_test(NAME matches_python
         COMMAND test_against_python ${CMAKE_CURRENT_SOURCE_DIR}/data/reference.csv)
