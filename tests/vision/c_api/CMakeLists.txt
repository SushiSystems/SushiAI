# CMakeLists.txt
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# Standalone test program proving SushiAI::vision_c builds and links via pure C ABI alone.

add_executable(sushiai_vision_c_tests test_vision_c.cpp)
target_link_libraries(sushiai_vision_c_tests PRIVATE SushiAI::vision_c GTest::gtest)
set_target_properties(sushiai_vision_c_tests PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
sushiai_apply_build_policy(sushiai_vision_c_tests)
sushiai_record_cases(sushiai_vision_c_tests test_vision_c.cpp)
sushiai_finish_test_program(sushiai_vision_c_tests)

if(WIN32)
    add_custom_command(TARGET sushiai_vision_c_tests POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:sushiai_vision_c>"
            "$<TARGET_FILE_DIR:sushiai_vision_c_tests>"
        COMMENT "Copying sushiai_vision_c.dll beside sushiai_vision_c_tests...")
endif()
