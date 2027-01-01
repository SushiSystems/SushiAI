# CMakeLists.txt
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# c_api: pure-C ABI module of SushiAI::vision_c; its shared library is composed in modules/CMakeLists.txt.

sushiai_add_module(
    NAME c_api
    TIER vision
    STANDALONE
    SOURCES
        source/vision_c.cpp
    PRIVATE_DEPENDS
        dtype
        execution
        failure
        graph
        vision/inference
    PRIVATE_DEFINITIONS
        SUSHIAI_VISION_C_EXPORTS
)
