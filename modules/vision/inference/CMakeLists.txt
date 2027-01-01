# CMakeLists.txt
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# inference: reusable vision inference, preprocessing, output readback and detection decoders.

sushiai_add_module(NAME inference TIER vision
    SOURCES
        source/anchor_detection_decoder.cpp
        source/anchor_output_stage.cpp
        source/decoded_outputs.cpp
        source/detection.cpp
        source/detection_decoder_registry.cpp
        source/detection_session.cpp
        source/free_detection_decoder.cpp
        source/free_output_stage.cpp
        source/host_readback.cpp
        source/image_preprocessor.cpp
        source/labelled_levels.cpp
        source/step_image_runner.cpp
        source/step_views.cpp
        source/test_time_augmentation.cpp
        source/tta_config.cpp
        source/view_transform.cpp
        source/yolox_detection_decoder.cpp
        source/yolox_output_stage.cpp
    PUBLIC_DEPENDS
        config
        execution
        failure
        nn
        shape
        train
        vision/detect
        vision/imaging
    PRIVATE_DEPENDS
        allocation
        dtype
        graph
        io
        profile
        seam
        vision/registration
        vision/training
    EXTERNAL_PUBLIC
        SushiRuntime::core
        SushiBLAS::sushiblas
    EXTERNAL_PRIVATE_LINKS
        ${SA_PROFILER_LINKS})
