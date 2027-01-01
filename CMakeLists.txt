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
    src/target_image.cpp
    src/blocklinear.cpp
    src/backend.cpp
    src/buffer_ops.cpp
    src/buffer_cache.cpp
    src/descriptor_decode.cpp
    src/graphics_pipeline.cpp
    src/nvn_format.cpp
    src/sampled_interface.cpp
    src/shader_cache.cpp
    src/shader_interface.cpp
    src/transform_feedback.cpp
    src/texture_cache.cpp
    src/texture_upload.cpp
    src/texture_decode.cpp
    src/descriptors.cpp
    src/present.cpp
    src/render.cpp
    src/transfer.cpp
    src/image_layout.cpp
    src/staging_ring.cpp
    src/storage_image.cpp
    src/texel_buffer.cpp
    src/indexed_textures.cpp
    src/vertex_scale.cpp
    src/vk_memory.cpp
    src/object_cache.cpp
    src/op_decode.cpp
    src/range_table.cpp
    src/vk_record.cpp
    src/vulkan_loader.cpp
)
target_include_directories(asagiri PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_definitions(asagiri PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN VK_NO_PROTOTYPES)
target_link_libraries(asagiri PRIVATE Vulkan::Headers Threads::Threads)
if(NOT WIN32)
    target_link_libraries(asagiri PRIVATE ${CMAKE_DL_LIBS})
endif()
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

    add_executable(asagiri_test_object_cache tests/test_object_cache.cpp)
    target_link_libraries(asagiri_test_object_cache PRIVATE asagiri)
    target_include_directories(asagiri_test_object_cache PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_options(asagiri_test_object_cache PRIVATE -Wall -Wextra)
    add_test(NAME asagiri_test_object_cache COMMAND asagiri_test_object_cache)
    set_tests_properties(asagiri_test_object_cache PROPERTIES TIMEOUT 30)

    add_executable(asagiri_test_submission_loop tests/test_submission_loop.cpp)
    target_link_libraries(asagiri_test_submission_loop PRIVATE asagiri Vulkan::Headers)
    if(NOT WIN32)
        target_link_libraries(asagiri_test_submission_loop PRIVATE ${CMAKE_DL_LIBS})
    endif()
    target_include_directories(asagiri_test_submission_loop PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_definitions(asagiri_test_submission_loop PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN VK_NO_PROTOTYPES)
    target_compile_options(asagiri_test_submission_loop PRIVATE -Wall -Wextra)
    add_test(NAME asagiri_test_submission_loop COMMAND asagiri_test_submission_loop)

    add_executable(asagiri_test_op_decode tests/test_op_decode.cpp)
    target_link_libraries(asagiri_test_op_decode PRIVATE asagiri)
    target_include_directories(asagiri_test_op_decode PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_options(asagiri_test_op_decode PRIVATE -Wall -Wextra)
    add_test(NAME asagiri_test_op_decode COMMAND asagiri_test_op_decode)

    function(asagiri_vulkan_test name)
        set(target asagiri_test_${name})
        add_executable(${target} tests/test_${name}.cpp ${ARGN})
        target_link_libraries(${target} PRIVATE asagiri Vulkan::Headers Threads::Threads)
        target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
        target_compile_definitions(${target} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN VK_NO_PROTOTYPES)
        target_compile_options(${target} PRIVATE -Wall -Wextra)
        add_test(NAME ${target} COMMAND ${target})
        set_tests_properties(${target} PROPERTIES TIMEOUT 60)
    endfunction()

    asagiri_vulkan_test(vulkan_loader)
    asagiri_vulkan_test(targets)
    asagiri_vulkan_test(v4_real_effect_point tests/render_fixture.cpp)
    asagiri_vulkan_test(dual_source tests/render_fixture.cpp)
    asagiri_vulkan_test(texture_core)
    asagiri_vulkan_test(texture_decode)
    asagiri_vulkan_test(perf_p1 tests/test_op_decode.cpp)
    target_compile_definitions(asagiri_test_perf_p1 PRIVATE ASAGIRI_TEST_COMPACT_STREAM)
    asagiri_vulkan_test(buffer_cache tests/render_fixture.cpp)
    asagiri_vulkan_test(compute_dispatch tests/render_fixture.cpp)
    asagiri_vulkan_test(unaligned_ssbo tests/render_fixture.cpp)
    asagiri_vulkan_test(storage_image tests/render_fixture.cpp)
    asagiri_vulkan_test(texel_buffer tests/render_fixture.cpp)
    asagiri_vulkan_test(textured_draw tests/render_fixture.cpp)
    asagiri_vulkan_test(transform_feedback tests/render_fixture.cpp)
    set_tests_properties(asagiri_test_transform_feedback PROPERTIES SKIP_RETURN_CODE 77)
    asagiri_vulkan_test(village_targets tests/render_fixture.cpp)
    asagiri_vulkan_test(sparse_draw tests/render_fixture.cpp)
    asagiri_vulkan_test(texture_transfer tests/render_fixture.cpp)
    asagiri_vulkan_test(present tests/render_fixture.cpp)
    asagiri_vulkan_test(shader_cache)
    asagiri_vulkan_test(graphics_pipeline src/vk_mock.cpp)
    asagiri_vulkan_test(perf_p2_mock src/vk_mock.cpp)
    asagiri_vulkan_test(perf_p2_vulkan tests/render_fixture.cpp)
    asagiri_vulkan_test(perf_p7 tests/render_fixture.cpp)
    asagiri_vulkan_test(perf_p9 tests/render_fixture.cpp)
    asagiri_vulkan_test(perf_wave3 tests/render_fixture.cpp)
    asagiri_vulkan_test(perf_wave5 tests/render_fixture.cpp)
    asagiri_vulkan_test(perf_wave6 tests/render_fixture.cpp)
    asagiri_vulkan_test(perf_wave7 tests/render_fixture.cpp)
    asagiri_vulkan_test(perf_wave10 tests/render_fixture.cpp)
    asagiri_vulkan_test(perf_wave11b tests/render_fixture.cpp)
    asagiri_vulkan_test(perf_wave11c tests/render_fixture.cpp)
    asagiri_vulkan_test(perf_wave11d tests/render_fixture.cpp)
    asagiri_vulkan_test(perf_wave12a1 tests/render_fixture.cpp)
    asagiri_vulkan_test(perf_wave12a2 tests/render_fixture.cpp)
    asagiri_vulkan_test(perf_wave12ab tests/render_fixture.cpp)
    asagiri_vulkan_test(perf_wave12replay tests/render_fixture.cpp)
    asagiri_vulkan_test(perf_wave12a3cd tests/render_fixture.cpp src/vk_mock.cpp)
    asagiri_vulkan_test(perf_wave12a3 tests/render_fixture.cpp)
    asagiri_vulkan_test(perf_wave13 tests/render_fixture.cpp src/vk_mock.cpp)
    asagiri_vulkan_test(perf_wave14 tests/render_fixture.cpp)
    asagiri_vulkan_test(perf_wave15 tests/render_fixture.cpp)
    asagiri_vulkan_test(perf_wave16 tests/render_fixture.cpp)
    asagiri_vulkan_test(perf_wave17 tests/render_fixture.cpp)
    asagiri_vulkan_test(perf_wave18 tests/render_fixture.cpp)
    asagiri_vulkan_test(perf_wave19 tests/render_fixture.cpp)
    asagiri_vulkan_test(perf_wave20 tests/render_fixture.cpp)
    set_source_files_properties(src/graphics_pipeline.cpp PROPERTIES COMPILE_DEFINITIONS ASAGIRI_TEST_PIPELINE)
    set_tests_properties(asagiri_test_perf_p9 PROPERTIES ENVIRONMENT "ASAGIRI_PROFILE=1")
    set_source_files_properties(src/asagiri_stub.cpp src/range_table.cpp PROPERTIES COMPILE_DEFINITIONS ASAGIRI_TEST_PUBLICATION)
    asagiri_vulkan_test(perf_p3 tests/render_fixture.cpp)
    asagiri_vulkan_test(vk_memory)
    asagiri_vulkan_test(staging_ring)
    asagiri_vulkan_test(image_layout src/vk_mock.cpp)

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

    add_executable(asagiri_test_range_table tests/test_range_table.cpp)
    target_link_libraries(asagiri_test_range_table PRIVATE asagiri Vulkan::Headers Threads::Threads)
    target_include_directories(asagiri_test_range_table PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_definitions(asagiri_test_range_table PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN VK_NO_PROTOTYPES)
    target_compile_options(asagiri_test_range_table PRIVATE -Wall -Wextra)
    add_test(NAME asagiri_test_range_table COMMAND asagiri_test_range_table)
    set_tests_properties(asagiri_test_range_table PROPERTIES TIMEOUT 60)
endif()
