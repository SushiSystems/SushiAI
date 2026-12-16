# CMakeLists.txt
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# vision: the vision domain; it may read core and layers and no other domain.
# A module is added by its folder and one line here.

add_subdirectory(imaging)
add_subdirectory(codecs)
add_subdirectory(detect)
add_subdirectory(segment)
add_subdirectory(importers)
add_subdirectory(exporters)
add_subdirectory(training)
add_subdirectory(blocks)
add_subdirectory(datasets)
add_subdirectory(registration)
add_subdirectory(inference)
add_subdirectory(c_api)
add_subdirectory(umbrella)

# The modules only the tests use; see cmake/SushiAITestProgram.cmake.
if(SA_BUILD_TESTS)
    add_subdirectory(darknet_forward_cases)
    add_subdirectory(darknet_import_cases)
    add_subdirectory(darknet_training_cases)
endif()
