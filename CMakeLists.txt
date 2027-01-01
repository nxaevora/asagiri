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

# Vulkan-Headers is fetched only when the parent project does not already
# provide the Vulkan::Headers target (for example the NXAevora engine, which
# adds Vulkan-Headers through CPM before add_subdirectory).
if(NOT TARGET Vulkan::Headers)
    include(FetchContent)
    FetchContent_Declare(
        vulkan_headers
        URL https://github.com/KhronosGroup/Vulkan-Headers/archive/refs/tags/v1.4.365.tar.gz
        URL_HASH SHA256=ed832b3292cce324ebba6522fd2d3004bf1b797fa49bfbcad0b302ff23d56abc
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(vulkan_headers)
endif()

find_package(Threads REQUIRED)

add_library(asagiri STATIC
    src/asagiri_stub.cpp
    src/op_decode.cpp
    src/range_table.cpp
    src/target_image.cpp
    src/vk_record.cpp
    src/vulkan_loader.cpp
)
target_include_directories(asagiri PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_definitions(asagiri PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN VK_NO_PROTOTYPES)
target_link_libraries(asagiri PRIVATE Vulkan::Headers Threads::Threads)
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

    add_executable(asagiri_test_object_decode tests/test_object_decode.cpp)
    target_link_libraries(asagiri_test_object_decode PRIVATE asagiri)
    target_compile_options(asagiri_test_object_decode PRIVATE -Wall -Wextra)
    add_test(NAME asagiri_test_object_decode COMMAND asagiri_test_object_decode)

    add_executable(asagiri_test_submission_loop tests/test_submission_loop.cpp)
    target_link_libraries(asagiri_test_submission_loop PRIVATE asagiri Vulkan::Headers)
    target_compile_definitions(asagiri_test_submission_loop PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN VK_NO_PROTOTYPES)
    target_compile_options(asagiri_test_submission_loop PRIVATE -Wall -Wextra)
    add_test(NAME asagiri_test_submission_loop COMMAND asagiri_test_submission_loop)

    add_executable(asagiri_test_op_decode tests/test_op_decode.cpp)
    target_link_libraries(asagiri_test_op_decode PRIVATE asagiri)
    target_include_directories(asagiri_test_op_decode PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_options(asagiri_test_op_decode PRIVATE -Wall -Wextra)
    add_test(NAME asagiri_test_op_decode COMMAND asagiri_test_op_decode)

    add_executable(asagiri_test_vk_record tests/test_vk_record.cpp src/vk_mock.cpp)
    target_link_libraries(asagiri_test_vk_record PRIVATE asagiri Vulkan::Headers)
    target_include_directories(asagiri_test_vk_record PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_definitions(asagiri_test_vk_record PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN VK_NO_PROTOTYPES)
    target_compile_options(asagiri_test_vk_record PRIVATE -Wall -Wextra)
    add_test(NAME asagiri_test_vk_record COMMAND asagiri_test_vk_record)

    add_executable(asagiri_test_host_buffer tests/test_host_buffer.cpp)
    target_include_directories(asagiri_test_host_buffer PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_options(asagiri_test_host_buffer PRIVATE -Wall -Wextra)
    add_test(NAME asagiri_test_host_buffer COMMAND asagiri_test_host_buffer)

    add_executable(asagiri_test_targets tests/test_targets.cpp)
    target_link_libraries(asagiri_test_targets PRIVATE asagiri Vulkan::Headers Threads::Threads)
    target_include_directories(asagiri_test_targets PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_definitions(asagiri_test_targets PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN VK_NO_PROTOTYPES)
    target_compile_options(asagiri_test_targets PRIVATE -Wall -Wextra)
    add_test(NAME asagiri_test_targets COMMAND asagiri_test_targets)

    add_executable(asagiri_test_range_table tests/test_range_table.cpp)
    target_link_libraries(asagiri_test_range_table PRIVATE asagiri Vulkan::Headers Threads::Threads)
    target_include_directories(asagiri_test_range_table PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_definitions(asagiri_test_range_table PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN VK_NO_PROTOTYPES)
    target_compile_options(asagiri_test_range_table PRIVATE -Wall -Wextra)
    add_test(NAME asagiri_test_range_table COMMAND asagiri_test_range_table)
endif()
