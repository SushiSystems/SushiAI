# CMakeLists.txt
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# The test program of the module vision/inference; see cmake/SushiAITestProgram.cmake.

sushiai_add_test_program(OWNER vision/inference
    SOURCES
        compile_detection_decoder.cpp
        compile_frame_view.cpp
        compile_view_detector.cpp
        compile_view_scorer.cpp
        test_step_views.cpp
        test_test_time_augmentation.cpp
        test_tta_config.cpp
        test_view_transform.cpp
        test_anchor_detection_decoder.cpp
        test_detection.cpp
        test_detection_decoder_registry.cpp
        test_detection_session.cpp
        test_free_detection_decoder.cpp
        test_host_readback.cpp
        test_image_preprocessor.cpp
        test_yolox_detection_decoder.cpp
    DEPENDS
        failure_expectations
        engine_fixture
        tensor_values
        scratch_files)
