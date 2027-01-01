# CMakeLists.txt
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# graph: the IR, its builder, the passes over it and the lowering to SushiBLAS.

sushiai_add_module(NAME graph TIER core
    SOURCES
        source/anchor_slot.cpp
        source/arena.cpp
        source/buffer_update_recorder.cpp
        source/builder.cpp
        source/cast_insertion.cpp
        source/compiled_step.cpp
        source/batch_norm_fusion.cpp
        source/convolution_channels.cpp
        source/convolution_fusion.cpp
        source/dropout_mask.cpp
        source/fake_quant_grid.cpp
        source/fusion.cpp
        source/fusion_section.cpp
        source/fusion_selector.cpp
        source/host_evaluation/broadcast.cpp
        source/host_evaluation/convolution.cpp
        source/host_evaluation/elementwise.cpp
        source/host_evaluation/linalg.cpp
        source/host_evaluation/loss.cpp
        source/host_evaluation/norm.cpp
        source/host_evaluation/quantize.cpp
        source/host_evaluation/shape.cpp
        source/host_evaluation/spatial.cpp
        source/host_evaluator.cpp
        source/inference_precision.cpp
        source/lowering.cpp
        source/lowering/activation.cpp
        source/lowering/broadcast.cpp
        source/lowering/context.cpp
        source/lowering/convolution.cpp
        source/lowering/detection_decode.cpp
        source/lowering/detection_loss.cpp
        source/lowering/elementwise.cpp
        source/lowering/fused.cpp
        source/lowering/loss.cpp
        source/lowering/mask.cpp
        source/lowering/quantize.cpp
        source/lowering/matmul.cpp
        source/lowering/norm.cpp
        source/lowering/random.cpp
        source/lowering/row_index.cpp
        source/lowering/shape.cpp
        source/lowering/spatial.cpp
        source/memory_plan.cpp
        source/norm_folding.cpp
        source/parameter_narrowing.cpp
        source/precision.cpp
        source/precision_section.cpp
        source/rematerialise.cpp
        source/rematerialise_section.cpp
        source/slice_sum_joining.cpp
        source/tensor_pool.cpp
    PUBLIC_DEPENDS allocation config dtype execution failure ops seam shape
    PRIVATE_DEPENDS device_kernels hash profile
    EXTERNAL_PUBLIC SushiRuntime::api SushiRuntime::core SushiLog::text
    EXTERNAL_PRIVATE_LINKS ${SA_PROFILER_LINKS})
