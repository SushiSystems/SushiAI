# CMakeLists.txt
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# The test program of the module vision/blocks; see cmake/SushiAITestProgram.cmake.

sushiai_add_test_program(OWNER vision/blocks
    SOURCES
        test_attention.cpp
        test_bottleneck.cpp
        test_c2f.cpp
        test_c2psa.cpp
        test_c3.cpp
        test_c3k.cpp
        test_c3k2.cpp
        test_conv_norm.cpp
        test_convnext_block.cpp
        test_decoupled_head.cpp
        test_detect_head.cpp
        test_focus.cpp
        test_global_response_norm.cpp
        test_patch_embed.cpp
        test_psa_block.cpp
        test_rotary_embedding_2d.cpp
        test_segment_head.cpp
        test_sppf.cpp
        test_squeeze_excite.cpp
        test_token_attention.cpp
        test_token_feed_forward.cpp
        test_token_norm.cpp
        test_token_pool.cpp
        test_vit_block.cpp
    DEPENDS
        autograd
        engine_fixture
        failure_expectations
        model_text
        seeded_noise
        tensor_values)
