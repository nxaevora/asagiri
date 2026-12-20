# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 the NXAevora contributors

cmake_minimum_required(VERSION 3.24)
project(asagiri_host_import LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

include(FetchContent)
FetchContent_Declare(
    vulkan_headers
    URL https://github.com/KhronosGroup/Vulkan-Headers/archive/refs/tags/v1.4.365.tar.gz
    URL_HASH SHA256=ed832b3292cce324ebba6522fd2d3004bf1b797fa49bfbcad0b302ff23d56abc
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(vulkan_headers)

find_program(GLSLANG_VALIDATOR glslangValidator REQUIRED)
set(READ_SPV_HEADER ${CMAKE_CURRENT_BINARY_DIR}/read_spv.h)
add_custom_command(
    OUTPUT ${READ_SPV_HEADER}
    COMMAND ${GLSLANG_VALIDATOR} -V --target-env vulkan1.1 --vn kReadCompSpv
            ${CMAKE_CURRENT_SOURCE_DIR}/read.comp -o ${READ_SPV_HEADER}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/read.comp
    VERBATIM
)

add_executable(asagiri-host-import
    main.cpp
    vk_loader.cpp
    host_memory.cpp
    probe_common.cpp
    gpu_context.cpp
    cases.cpp
    bench.cpp
)
add_custom_target(read_spv_header DEPENDS ${READ_SPV_HEADER})
add_dependencies(asagiri-host-import read_spv_header)
target_include_directories(asagiri-host-import PRIVATE
    ${CMAKE_CURRENT_BINARY_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(asagiri-host-import PRIVATE Vulkan::Headers)
target_compile_definitions(asagiri-host-import PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN VK_NO_PROTOTYPES)
target_compile_options(asagiri-host-import PRIVATE -Wall -Wextra)
