# SushiAIProject.cmake
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# sushiai_is_top_level(<out>)
#
# Sets <out> in the caller to ON when SushiAI is the top-level project and to OFF when a consumer
# pulls the tree in with add_subdirectory. CMake 3.20, the minimum, has no PROJECT_IS_TOP_LEVEL.
function(sushiai_is_top_level out)
    if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
        set(${out} ON PARENT_SCOPE)
    else()
        set(${out} OFF PARENT_SCOPE)
    endif()
endfunction()

# sushiai_check_version_header()
#
# Stops the configure when SUSHIAI_VERSION_STRING in
# modules/core/version/include/SushiAI/version.hpp differs from PROJECT_VERSION. The header states
# the version by hand, so it needs no generated file on the include path.
function(sushiai_check_version_header)
    set(header "${PROJECT_SOURCE_DIR}/modules/core/version/include/SushiAI/version.hpp")
    file(STRINGS "${header}" version_line REGEX "^#define SUSHIAI_VERSION_STRING ")
    string(REGEX MATCH "\"([0-9]+\\.[0-9]+\\.[0-9]+)\"" unused "${version_line}")
    if(NOT CMAKE_MATCH_1 STREQUAL PROJECT_VERSION)
        message(FATAL_ERROR
            "Version mismatch: project() says ${PROJECT_VERSION}, "
            "modules/core/version/include/SushiAI/version.hpp says ${CMAKE_MATCH_1}. "
            "Update both; they state the same version.")
    endif()
endfunction()

# sushiai_add_test_tree()
#
# Adds tests/ and enables CTest when SA_BUILD_TESTS is ON. With tests off, enable_testing() is not
# called, so no CTestTestfile.cmake reports success over an empty suite. It runs in the root
# directory's scope, so the root CTestTestfile.cmake is written.
macro(sushiai_add_test_tree)
    if(SA_BUILD_TESTS)
        enable_testing()
        add_subdirectory("${PROJECT_SOURCE_DIR}/tests" "${PROJECT_BINARY_DIR}/tests")
    endif()
endmacro()
