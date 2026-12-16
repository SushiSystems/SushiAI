# CMakeLists.txt
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# umbrella: the header that includes every header of vision.

sushiai_add_module(NAME umbrella TIER vision
    PUBLIC_DEPENDS
        vision/blocks
        vision/codecs
        vision/datasets
        vision/detect
        vision/exporters
        vision/imaging
        vision/importers
        vision/inference
        vision/registration
        vision/segment
        vision/training)
