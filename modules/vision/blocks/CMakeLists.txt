# CMakeLists.txt
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# blocks: the model blocks of the YOLO family, the ViT and the ConvNeXt, built from nn layers.

sushiai_add_module(NAME blocks TIER vision
    SOURCES
        source/attention.cpp
        source/bottleneck.cpp
        source/c2f.cpp
        source/c2psa.cpp
        source/c3.cpp
        source/c3k.cpp
        source/c3k2.cpp
        source/conv_norm.cpp
        source/convnext_block.cpp
        source/decoupled_head.cpp
        source/detect_head.cpp
        source/focus.cpp
        source/global_response_norm.cpp
        source/patch_embed.cpp
        source/psa_block.cpp
        source/rotary_embedding_2d.cpp
        source/segment_head.cpp
        source/sppf.cpp
        source/squeeze_excite.cpp
        source/token_attention.cpp
        source/token_feed_forward.cpp
        source/token_norm.cpp
        source/token_pool.cpp
        source/transformer_attributes.cpp
        source/vit_block.cpp
    PUBLIC_DEPENDS config failure graph nn shape vision/detect
    PRIVATE_DEPENDS dtype
    EXTERNAL_PUBLIC SushiRuntime::core)
