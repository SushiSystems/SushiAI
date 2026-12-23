# tests/layers/nn

The tests of the module `layers/nn`, one file per header of `modules/layers/nn/include/`. The suite prefix of a case gives its ctest label.

## Test files

Each test file has a page beside it that says what its cases pin.

| Test file | Page |
| --- | --- |
| `test_layer_stack.cpp` | [`test_layer_stack.md`](test_layer_stack.md) |
| `test_leaky_relu.cpp` | [`test_leaky_relu.md`](test_leaky_relu.md) |
| `test_max_pool2d/test_layer.cpp` | [`test_max_pool2d/test_layer.md`](test_max_pool2d/test_layer.md) |
| `test_mish.cpp` | [`test_mish.md`](test_mish.md) |
| `test_model_graph.cpp` | [`test_model_graph.md`](test_model_graph.md) |
| `test_model_outputs.cpp` | [`test_model_outputs.md`](test_model_outputs.md) |
| `test_norm_fold.cpp` | [`test_norm_fold.md`](test_norm_fold.md) |
| `test_module.cpp` | [`test_module.md`](test_module.md) |
| `test_module_list.cpp` | [`test_module_list.md`](test_module_list.md) |
| `test_node.cpp` | [`test_node.md`](test_node.md) |
| `test_node_registry.cpp` | [`test_node_registry.md`](test_node_registry.md) |
| `test_silu.cpp` | [`test_silu.md`](test_silu.md) |
| `test_trace.cpp` | [`test_trace.md`](test_trace.md) |
| `test_unflatten.cpp` | [`test_unflatten.md`](test_unflatten.md) |
| `test_upsample2d.cpp` | [`test_upsample2d.md`](test_upsample2d.md) |
| `test_built_rows.cpp` | [`test_built_rows.md`](test_built_rows.md) |
| `test_conv2d/test_layer.cpp` | [`test_conv2d/test_layer.md`](test_conv2d/test_layer.md) |
| `test_layer_registry.cpp` | [`test_layer_registry.md`](test_layer_registry.md) |
| `test_embedding.cpp` | [`test_embedding.md`](test_embedding.md) |
| `test_init.cpp` | [`test_init.md`](test_init.md) |
| `test_layer_norm.cpp` | [`test_layer_norm.md`](test_layer_norm.md) |
| `test_model_state.cpp` | [`test_model_state.md`](test_model_state.md) |
| `test_add.cpp` | [`test_add.md`](test_add.md) |
| `test_elementwise_binary.cpp` | [`test_elementwise_binary.md`](test_elementwise_binary.md) |
| `test_softmax.cpp` | [`test_softmax.md`](test_softmax.md) |
| `test_transpose.cpp` | [`test_transpose.md`](test_transpose.md) |
| `test_conv2d/test_groups.cpp` | [`test_conv2d/test_groups.md`](test_conv2d/test_groups.md) |
| `test_conv2d/test_standardization.cpp` | [`test_conv2d/test_standardization.md`](test_conv2d/test_standardization.md) |
| `test_max_pool2d/test_end_padding.cpp` | [`test_max_pool2d/test_end_padding.md`](test_max_pool2d/test_end_padding.md) |
| `test_avg_pool2d.cpp` | [`test_avg_pool2d.md`](test_avg_pool2d.md) |
| `test_batch_norm2d.cpp` | [`test_batch_norm2d.md`](test_batch_norm2d.md) |
| `test_buffer.cpp` | [`test_buffer.md`](test_buffer.md) |
| `test_channel_slice.cpp` | [`test_channel_slice.md`](test_channel_slice.md) |
| `test_concat.cpp` | [`test_concat.md`](test_concat.md) |
| `test_cosine_linear.cpp` | [`test_cosine_linear.md`](test_cosine_linear.md) |
| `compile_unit_rows.cpp` | [`compile_unit_rows.md`](compile_unit_rows.md) |
| `test_drop_path.cpp` | [`test_drop_path.md`](test_drop_path.md) |
| `test_group_norm.cpp` | [`test_group_norm.md`](test_group_norm.md) |
| `test_layer_scale.cpp` | [`test_layer_scale.md`](test_layer_scale.md) |
| `compile_weight_adapter.cpp` | [`compile_weight_adapter.md`](compile_weight_adapter.md) |
| `test_adapter_options.cpp` | [`test_adapter_options.md`](test_adapter_options.md) |
| `test_adapter_registry.cpp` | [`test_adapter_registry.md`](test_adapter_registry.md) |
| `test_adapter_slot.cpp` | [`test_adapter_slot.md`](test_adapter_slot.md) |
| `test_lora_adapter.cpp` | [`test_lora_adapter.md`](test_lora_adapter.md) |
| `test_fake_quant_adapter.cpp` | [`test_fake_quant_adapter.md`](test_fake_quant_adapter.md) |
| `test_fake_quant_options.cpp` | [`test_fake_quant_options.md`](test_fake_quant_options.md) |
| `compile_quantized_port.cpp` | [`compile_quantized_port.md`](compile_quantized_port.md) |
| `test_logit_scale.cpp` | [`test_logit_scale.md`](test_logit_scale.md) |
| `test_dora_adapter.cpp` | [`test_dora_adapter.md`](test_dora_adapter.md) |
| `test_rms_norm.cpp` | [`test_rms_norm.md`](test_rms_norm.md) |
| `test_conv_transpose2d.cpp` | [`test_conv_transpose2d.md`](test_conv_transpose2d.md) |
| `test_gated_feed_forward.cpp` | [`test_gated_feed_forward.md`](test_gated_feed_forward.md) |
| `test_rotary_turn.cpp` | [`test_rotary_turn.md`](test_rotary_turn.md) |
| `test_layer_stack.cpp, tests/core/config/test_value.cpp, tests/core/config/test_train_config.cpp, tests/core/config/test_model_config.cpp` | [`test_layer_stack.md`](test_layer_stack.md) |
| `test_depthwise_conv2d.cpp` | [`test_depthwise_conv2d.md`](test_depthwise_conv2d.md) |
| `test_dropout.cpp` | [`test_dropout.md`](test_dropout.md) |
| `test_embedding.cpp` | [`test_embedding.md`](test_embedding.md) |
| `test_flatten.cpp` | [`test_flatten.md`](test_flatten.md) |
| `test_global_avg_pool.cpp` | [`test_global_avg_pool.md`](test_global_avg_pool.md) |
| `test_host_table.cpp` | [`test_host_table.md`](test_host_table.md) |
| `test_identity.cpp` | [`test_identity.md`](test_identity.md) |
| `test_layer_norm.cpp` | [`test_layer_norm.md`](test_layer_norm.md) |
| `test_input_leaves.cpp` | [`test_input_leaves.md`](test_input_leaves.md) |
| `test_layers.cpp, tests/core/autograd/test_backward.cpp` | [`test_layers.md`](test_layers.md) |
| `test_layers.cpp, tests/core/autograd/test_backward.cpp` | [`test_layers.md`](test_layers.md) |
