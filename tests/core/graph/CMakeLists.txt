# CMakeLists.txt
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# The test program of the module graph; see cmake/SushiAITestProgram.cmake.

sushiai_add_test_program(OWNER graph
    SOURCES
        compile_step_recording.cpp
        lowering/test_activation.cpp
        lowering/test_all.cpp
        lowering/test_broadcast.cpp
        lowering/test_context.cpp
        lowering/test_convolution.cpp
        lowering/test_elementwise.cpp
        lowering/test_fused.cpp
        lowering/test_detection_decode.cpp
        lowering/test_detection_loss.cpp
        lowering/test_loss.cpp
        lowering/test_mask.cpp
        lowering/test_matmul.cpp
        lowering/test_norm.cpp
        lowering/test_quantize.cpp
        lowering/test_random.cpp
        lowering/test_row_index.cpp
        lowering/test_rule.cpp
        lowering/test_shape.cpp
        lowering/test_spatial.cpp
        lowering/test_unlowered.cpp
        test_arena.cpp
        test_batch_norm_fusion.cpp
        test_buffer_update_recorder.cpp
        test_builder.cpp
        test_cast_insertion.cpp
        test_compiled_step.cpp
        test_convolution_fusion.cpp
        test_dropout_mask.cpp
        test_anchor_slot.cpp
        test_fake_quant_grid.cpp
        test_fusion.cpp
        test_fusion_section.cpp
        test_fusion_selector.cpp
        test_host_evaluator.cpp
        test_in_memory_descent_recorder.cpp
        test_in_memory_precision_policy.cpp
        test_in_memory_step_recorder.cpp
        test_ir.cpp
        test_lowering/test_batch_norm.cpp
        test_lowering/test_batch_norm_activation.cpp
        test_lowering/test_convolution.cpp
        test_lowering/test_hand_values.cpp
        test_lowering/test_host_values.cpp
        test_memory_plan.cpp
        test_inference_precision.cpp
        test_node_range.cpp
        test_parameter_narrowing.cpp
        test_norm_folding.cpp
        test_permuted_copy.cpp
        test_precision.cpp
        test_precision_section.cpp
        test_rematerialise.cpp
        test_rematerialise_section.cpp
        test_replay_prelude.cpp
        test_run_counter.cpp
        test_state_id.cpp
        test_step_recorder.cpp
        test_tensor_pool.cpp
        test_tensor_source.cpp
        test_traced.cpp
    DEVICE_SOURCES
    DEPENDS
        failure_expectations
        seeded_noise
        tensor_values)
