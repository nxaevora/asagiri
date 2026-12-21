# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 the NXAevora contributors

cmake_minimum_required(VERSION 3.24)
project(asagiri LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

option(ASAGIRI_BUILD_TESTS "Build the Asagiri host tests" ON)

add_library(asagiri STATIC
    src/asagiri_stub.cpp
)
target_include_directories(asagiri PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_options(asagiri PRIVATE -Wall -Wextra)

if(ASAGIRI_BUILD_TESTS)
    enable_testing()

    add_executable(asagiri_test_interface_c tests/test_interface.c)
    target_link_libraries(asagiri_test_interface_c PRIVATE asagiri)
    target_compile_options(asagiri_test_interface_c PRIVATE -Wall -Wextra)
    set_target_properties(asagiri_test_interface_c PROPERTIES LINKER_LANGUAGE CXX)
    add_test(NAME asagiri_test_interface_c COMMAND asagiri_test_interface_c)

    add_executable(asagiri_test_interface_cpp tests/test_interface.cpp)
    target_link_libraries(asagiri_test_interface_cpp PRIVATE asagiri)
    target_compile_options(asagiri_test_interface_cpp PRIVATE -Wall -Wextra)
    add_test(NAME asagiri_test_interface_cpp COMMAND asagiri_test_interface_cpp)

    add_executable(asagiri_test_stub tests/test_stub.cpp)
    target_link_libraries(asagiri_test_stub PRIVATE asagiri)
    target_compile_options(asagiri_test_stub PRIVATE -Wall -Wextra)
    add_test(NAME asagiri_test_stub COMMAND asagiri_test_stub)
endif()
