# CMakeLists.txt
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# device_kernels: internal SYCL device-kernel launch functions compiled once into sushiai_device.

sushiai_add_module(
    NAME device_kernels
    TIER core
    STANDALONE
    SOURCES
        source/accumulation_kernels.cpp
        source/adamw_kernels.cpp
        source/adopt_kernels.cpp
        source/agreement_mask_kernels.cpp
        source/assignment_leaf_kernels.cpp
        source/assignment_ranking_kernels.cpp
        source/batch_norm_folds.cpp
        source/batch_norm_kernels.cpp
        source/blend_kernels.cpp
        source/detection_decode_kernels.cpp
        source/elementwise_kernels.cpp
        source/ema_kernels.cpp
        source/free_box_loss_kernels.cpp
        source/fused_gelu_kernels.cpp
        source/fused_kernels.cpp
        source/fused_relu_kernels.cpp
        source/fused_sigmoid_kernels.cpp
        source/fused_tanh_kernels.cpp
        source/gradient_clip_kernels.cpp
        source/gradient_transform_kernels.cpp
        source/lamb_kernels.cpp
        source/lion_kernels.cpp
        source/schedule_free_kernels.cpp
        source/sharpness_kernels.cpp
        source/logistic_loss_kernels.cpp
        source/loss_kernels.cpp
        source/mask_kernels.cpp
        source/muon_kernels.cpp
        source/norm_kernels.cpp
        source/overflow_kernels.cpp
        source/quantize_kernels.cpp
        source/sgd_kernels.cpp
        source/top_rows_kernels.cpp
    DEVICE_SOURCES
        source/accumulation_kernels.cpp
        source/adamw_kernels.cpp
        source/adopt_kernels.cpp
        source/agreement_mask_kernels.cpp
        source/assignment_leaf_kernels.cpp
        source/assignment_ranking_kernels.cpp
        source/batch_norm_folds.cpp
        source/batch_norm_kernels.cpp
        source/blend_kernels.cpp
        source/detection_decode_kernels.cpp
        source/elementwise_kernels.cpp
        source/ema_kernels.cpp
        source/free_box_loss_kernels.cpp
        source/fused_gelu_kernels.cpp
        source/fused_kernels.cpp
        source/fused_relu_kernels.cpp
        source/fused_sigmoid_kernels.cpp
        source/fused_tanh_kernels.cpp
        source/gradient_clip_kernels.cpp
        source/gradient_transform_kernels.cpp
        source/lamb_kernels.cpp
        source/lion_kernels.cpp
        source/schedule_free_kernels.cpp
        source/sharpness_kernels.cpp
        source/logistic_loss_kernels.cpp
        source/loss_kernels.cpp
        source/mask_kernels.cpp
        source/muon_kernels.cpp
        source/norm_kernels.cpp
        source/overflow_kernels.cpp
        source/quantize_kernels.cpp
        source/sgd_kernels.cpp
        source/top_rows_kernels.cpp
    EXTERNAL_PUBLIC
        SushiBLAS::sushiblas
        SushiRuntime::core
        SushiRuntime::api
    PRIVATE_DEFINITIONS
        SUSHIAI_BUILDING_DEVICE
)
