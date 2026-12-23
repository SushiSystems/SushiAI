# CMakeLists.txt
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# Standalone test program proving SushiAI::vision_c builds and links via pure C ABI alone.

add_executable(sushiai_vision_c_tests test_vision_c/test_arguments.cpp)
target_link_libraries(sushiai_vision_c_tests PRIVATE SushiAI::vision_c GTest::gtest)
set_target_properties(sushiai_vision_c_tests PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
sushiai_apply_build_policy(sushiai_vision_c_tests)
sushiai_record_cases(sushiai_vision_c_tests test_vision_c/test_arguments.cpp)
sushiai_finish_test_program(sushiai_vision_c_tests)

# A detection through the C interface, over files the C++ library writes.
add_executable(sushiai_vision_c_detect_tests test_vision_c/test_detect.cpp)
sushiai_module_target(engine_fixture sushiai_fixture_target)
sushiai_module_target(failure_expectations sushiai_expectations_target)
sushiai_module_target(scratch_files sushiai_scratch_target)
target_link_libraries(sushiai_vision_c_detect_tests
    PRIVATE
        SushiAI::vision_c
        sushiai
        sushiai_vision
        GTest::gtest
        ${sushiai_fixture_target}
        ${sushiai_expectations_target}
        ${sushiai_scratch_target})
target_include_directories(sushiai_vision_c_detect_tests
    PRIVATE "${PROJECT_SOURCE_DIR}/tests/vision/inference")
set_target_properties(sushiai_vision_c_detect_tests
    PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
sushiai_apply_build_policy(sushiai_vision_c_detect_tests)
sushiai_record_cases(sushiai_vision_c_detect_tests test_vision_c/test_detect.cpp)
sushiai_finish_test_program(sushiai_vision_c_detect_tests)

if(WIN32)
    foreach(program sushiai_vision_c_tests sushiai_vision_c_detect_tests)
        add_custom_command(TARGET ${program} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:sushiai_vision_c>"
                "$<TARGET_FILE_DIR:${program}>"
            COMMENT "Copying sushiai_vision_c.dll beside ${program}...")
    endforeach()
endif()
