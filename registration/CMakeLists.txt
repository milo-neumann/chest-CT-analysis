cmake_minimum_required(VERSION 3.20)

project(CTRegistration LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ITK REQUIRED)
include(${ITK_USE_FILE})

# Registration executable
add_executable(CTRegistration main.cpp)
target_link_libraries(CTRegistration PRIVATE ${ITK_LIBRARIES})

# Validation executable
add_executable(CTValidation validation.cpp)
target_link_libraries(CTValidation PRIVATE ${ITK_LIBRARIES})