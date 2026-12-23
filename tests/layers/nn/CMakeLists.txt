# CMakeLists.txt
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# The test program of the module nn; see cmake/SushiAITestProgram.cmake.

sushiai_add_test_program(OWNER nn
    SOURCES
        compile_weight_adapter.cpp
        test_adapter_options.cpp
        test_adapter_registry.cpp
        test_adapter_slot.cpp
        test_add.cpp
        test_avg_pool2d.cpp
        test_batch_norm2d.cpp
        test_buffer.cpp
        test_built_rows.cpp
        test_channel_slice.cpp
        test_concat.cpp
        test_cosine_linear.cpp
        compile_unit_rows.cpp
        test_dora_adapter.cpp
        test_drop_path.cpp
        test_gated_feed_forward.cpp
        test_group_norm.cpp
        test_layer_scale.cpp
        test_rms_norm.cpp
        test_rotary_turn.cpp
        test_conv2d/test_groups.cpp
        test_conv2d/test_layer.cpp
        test_conv2d/test_standardization.cpp
        test_conv_transpose2d.cpp
        test_depthwise_conv2d.cpp
        test_dropout.cpp
        test_elementwise_binary.cpp
        test_embedding.cpp
        test_flatten.cpp
        test_global_avg_pool.cpp
        test_host_table.cpp
        test_identity.cpp
        test_init.cpp
        test_init_policy_reader.cpp
        test_input_leaves.cpp
        test_layer.cpp
        test_layer_node.cpp
        test_layer_norm.cpp
        test_logit_scale.cpp
        test_lora_adapter.cpp
        test_fake_quant_adapter.cpp
        test_fake_quant_options.cpp
        compile_quantized_port.cpp
        test_layer_registry.cpp
        test_layer_stack.cpp
        test_layers.cpp
        test_leaky_relu.cpp
        test_loss.cpp
        test_max_pool2d/test_end_padding.cpp
        test_max_pool2d/test_layer.cpp
        test_mish.cpp
        test_model_graph.cpp
        test_model_outputs.cpp
        test_model_state.cpp
        test_module.cpp
        test_module_list.cpp
        test_module_node.cpp
        test_node.cpp
        test_node_attributes.cpp
        test_node_registry.cpp
        test_norm_fold.cpp
        test_silu.cpp
        test_softmax.cpp
        test_trace.cpp
        test_transpose.cpp
        test_unflatten.cpp
        test_upsample2d.cpp
    DEPENDS
        failure_expectations
        layer_rows
        layer_traces
        model_text
        reference_files
        seeded_noise
        tensor_values)
