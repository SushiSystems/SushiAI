# CMakeLists.txt
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# nn: the layers, the model graph, the model state and the node registry.

sushiai_add_module(NAME nn TIER layers
    SOURCES
        source/adapter_options.cpp
        source/adapter_registry.cpp
        source/adapter_slot.cpp
        source/add.cpp
        source/avg_pool2d.cpp
        source/batch_norm2d.cpp
        source/built_rows.cpp
        source/channel_slice.cpp
        source/concat.cpp
        source/conv2d.cpp
        source/conv_transpose2d.cpp
        source/cosine_linear.cpp
        source/depthwise_conv2d.cpp
        source/dora_adapter.cpp
        source/drop_path.cpp
        source/dropout.cpp
        source/fake_quant_adapter.cpp
        source/fake_quant_options.cpp
        source/elementwise_binary.cpp
        source/embedding.cpp
        source/flatten.cpp
        source/gated_feed_forward.cpp
        source/global_avg_pool.cpp
        source/group_norm.cpp
        source/grouped_convolution.cpp
        source/identity.cpp
        source/init.cpp
        source/init_policy_reader.cpp
        source/layer_node.cpp
        source/layer_norm.cpp
        source/layer_registry.cpp
        source/layer_scale.cpp
        source/layer_stack.cpp
        source/layers.cpp
        source/leaky_relu.cpp
        source/logit_scale.cpp
        source/lora_adapter.cpp
        source/max_pool2d.cpp
        source/mish.cpp
        source/model_graph.cpp
        source/model_outputs.cpp
        source/model_state.cpp
        source/node_attributes.cpp
        source/node_registry.cpp
        source/norm_fold.cpp
        source/rms_norm.cpp
        source/rotary_turn.cpp
        source/silu.cpp
        source/softmax.cpp
        source/standardized_weight.cpp
        source/trace.cpp
        source/trailing_window.cpp
        source/transpose.cpp
        source/unflatten.cpp
        source/unit_rows.cpp
        source/upsample2d.cpp
        source/window_attributes.cpp
    PUBLIC_DEPENDS config dtype failure graph seam shape
    PRIVATE_DEPENDS allocation execution
    EXTERNAL_PUBLIC SushiRuntime::core
    EXTERNAL_PRIVATE_LINKS SushiLog::text)
