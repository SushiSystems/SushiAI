# CMakeLists.txt
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# The modules, tier by tier, and the two libraries they are archived into.
# The functions are in cmake/SushiAIModule.cmake and the tier table in
# cmake/SushiAILayers.cmake.

include(SushiAIModule)

# The internal modules of the tests link GTest.
if(SA_BUILD_TESTS)
    find_package(GTest CONFIG REQUIRED)
    sushiai_promote_imported(GTest::gtest)
endif()

add_subdirectory(core)
add_subdirectory(layers)

sushiai_add_device_library()

sushiai_add_library(NAME sushiai EXPORT_NAME sushiai
    UMBRELLA "${CMAKE_CURRENT_SOURCE_DIR}/layers/umbrella/include/SushiAI/SushiAI.hpp"
    DEPENDS sushiai_device)

# A domain is its own library in the same export set; see
# docs/design/DOMAIN_MODULES/README.md.
if(SA_BUILD_VISION)
    add_subdirectory(vision)

    sushiai_add_library(NAME sushiai_vision EXPORT_NAME vision
        UMBRELLA "${CMAKE_CURRENT_SOURCE_DIR}/vision/umbrella/include/SushiAI/vision.hpp"
        DEPENDS sushiai)

    sushiai_add_vision_c_library()
endif()

if(SA_BUILD_LANGUAGE)
    add_subdirectory(language)

    sushiai_add_library(NAME sushiai_language EXPORT_NAME language
        UMBRELLA "${CMAKE_CURRENT_SOURCE_DIR}/language/umbrella/include/SushiAI/language.hpp"
        DEPENDS sushiai)
endif()

install(EXPORT SushiAITargets
    FILE SushiAITargets.cmake
    NAMESPACE SushiAI::
    DESTINATION "${SA_INSTALL_CMAKEDIR}"
)

# The same targets, usable from a build tree without installing.
export(EXPORT SushiAITargets
    FILE "${PROJECT_BINARY_DIR}/SushiAITargets.cmake"
    NAMESPACE SushiAI::
)
