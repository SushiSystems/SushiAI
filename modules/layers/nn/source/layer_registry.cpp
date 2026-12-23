/**************************************************************************/
/* layer_registry.cpp                                                     */
/**************************************************************************/
/*                          This file is part of:                         */
/*                                 SushiAI                                */
/*                 https://github.com/SushiSystems/SushiAI                */
/*                         https://sushisystems.io                        */
/**************************************************************************/
/* Copyright (c) 2026-present Mustafa Garip & Sushi Systems               */
/*                                                                        */
/* Licensed under the Apache License, Version 2.0 (the "License"); you    */
/* may not use this file except in compliance with the License. You may   */
/* obtain a copy of the License at                                        */
/*                                                                        */
/*     https://www.apache.org/licenses/LICENSE-2.0                        */
/*                                                                        */
/* Unless required by applicable law or agreed to in writing, software    */
/* distributed under the License is distributed on an "AS IS" BASIS,      */
/* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or        */
/* implied. See the License for the specific language governing           */
/* permissions and limitations under the License.                         */
/**************************************************************************/

/**
 * @file layer_registry.cpp
 * @brief Implements register_layers and the layer stack builder.
 * @author Mustafa Garip
 */

#include <SushiAI/nn/layer_registry.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/nn/add.hpp>
#include <SushiAI/nn/avg_pool2d.hpp>
#include <SushiAI/nn/batch_norm2d.hpp>
#include <SushiAI/nn/channel_slice.hpp>
#include <SushiAI/nn/concat.hpp>
#include <SushiAI/nn/conv2d.hpp>
#include <SushiAI/nn/conv_transpose2d.hpp>
#include <SushiAI/nn/cosine_linear.hpp>
#include <SushiAI/nn/drop_path.hpp>
#include <SushiAI/nn/dropout.hpp>
#include <SushiAI/nn/elementwise_binary.hpp>
#include <SushiAI/nn/embedding.hpp>
#include <SushiAI/nn/flatten.hpp>
#include <SushiAI/nn/gated_feed_forward.hpp>
#include <SushiAI/nn/global_avg_pool.hpp>
#include <SushiAI/nn/group_norm.hpp>
#include <SushiAI/nn/layer_norm.hpp>
#include <SushiAI/nn/logit_scale.hpp>
#include <SushiAI/nn/layer_scale.hpp>
#include <SushiAI/nn/layers.hpp>
#include <SushiAI/nn/leaky_relu.hpp>
#include <SushiAI/nn/max_pool2d.hpp>
#include <SushiAI/nn/mish.hpp>
#include <SushiAI/nn/node_registry.hpp>
#include <SushiAI/nn/rms_norm.hpp>
#include <SushiAI/nn/rotary_turn.hpp>
#include <SushiAI/nn/silu.hpp>
#include <SushiAI/nn/softmax.hpp>
#include <SushiAI/nn/transpose.hpp>
#include <SushiAI/nn/unflatten.hpp>
#include <SushiAI/nn/upsample2d.hpp>

namespace SushiAI
{
    namespace NN
    {
        namespace
        {
            /** @brief Reports whether row @p index reads port 0 of the row before it only. */
            bool reads_previous_row_only(const Config::LayerSpec& spec, std::size_t index)
            {
                if (spec.from.size() != 1 || !spec.from[0].port.empty())
                    return false;

                const std::int64_t previous = index == 0
                                                  ? Config::K_MODEL_INPUT
                                                  : static_cast<std::int64_t>(index) - 1;
                return spec.from[0].node == previous;
            }

            /** @brief Reports whether @p model publishes nothing, or its last row whole only. */
            bool publishes_last_row_only(const Config::ModelSpec& model)
            {
                if (model.outputs.empty())
                    return true;

                if (model.outputs.size() != 1 || !model.outputs[0].port.empty())
                    return false;

                return model.outputs[0].node ==
                       static_cast<std::int64_t>(model.layers.size()) - 1;
            }

            /** @brief Joins the layer types of @p registry into "'a', 'b'" for a diagnostic. */
            std::string list_layer_types(const NodeRegistry& registry)
            {
                std::string listed;
                for (const LayerEntry& entry : registry.layers())
                {
                    if (!listed.empty())
                        listed.append(", ");

                    listed.append("'").append(entry.type).append("'");
                }

                return listed;
            }
        } // namespace

        Status register_layers(NodeRegistry& registry) noexcept
        {
            SA_TRY(registry.add(LayerEntry{"linear", &make_linear}));
            SA_TRY(registry.add(LayerEntry{"cosine_linear", &make_cosine_linear}));
            SA_TRY(registry.add(LayerEntry{"gelu", &make_gelu}));
            SA_TRY(registry.add(LayerEntry{"relu", &make_relu}));
            SA_TRY(registry.add(LayerEntry{"tanh", &make_tanh}));
            SA_TRY(registry.add(LayerEntry{"sigmoid", &make_sigmoid}));
            SA_TRY(registry.add(LayerEntry{"leaky_relu", &make_leaky_relu}));
            SA_TRY(registry.add(LayerEntry{"unflatten", &make_unflatten}));
            SA_TRY(registry.add(LayerEntry{"conv2d", &make_conv2d}));
            SA_TRY(registry.add(LayerEntry{"conv_transpose2d", &make_conv_transpose2d}));
            SA_TRY(registry.add(LayerEntry{"maxpool2d", &make_maxpool2d}));
            SA_TRY(registry.add(LayerEntry{"avgpool2d", &make_avgpool2d}));
            SA_TRY(registry.add(LayerEntry{"global_avgpool", &make_global_avgpool}));
            SA_TRY(registry.add(LayerEntry{"flatten", &make_flatten}));
            SA_TRY(registry.add(LayerEntry{"upsample", &make_upsample}));
            SA_TRY(registry.add(LayerEntry{"silu", &make_silu}));
            SA_TRY(registry.add(LayerEntry{"mish", &make_mish}));
            SA_TRY(registry.add(LayerEntry{"slice_channels", &make_slice_channels}));
            SA_TRY(registry.add(NodeEntry{"batchnorm2d", &make_batch_norm2d_node}));
            SA_TRY(registry.add(NodeEntry{"concat", &make_concat_node}));
            SA_TRY(registry.add(NodeEntry{"add", &make_add_node}));
            SA_TRY(registry.add(NodeEntry{"embedding", &make_embedding_node}));
            SA_TRY(registry.add(NodeEntry{"layernorm", &make_layer_norm_node}));
            SA_TRY(registry.add(NodeEntry{"dropout", &make_dropout_node}));
            SA_TRY(registry.add(NodeEntry{"mul", &make_mul_node}));
            SA_TRY(registry.add(NodeEntry{"maximum", &make_maximum_node}));
            SA_TRY(registry.add(NodeEntry{"logit_scale", &make_logit_scale_node}));
            SA_TRY(registry.add(NodeEntry{"sub", &make_sub_node}));
            SA_TRY(registry.add(NodeEntry{"div", &make_div_node}));
            SA_TRY(registry.add(NodeEntry{"softmax", &make_softmax_node}));
            SA_TRY(registry.add(NodeEntry{"transpose", &make_transpose_node}));
            SA_TRY(registry.add(NodeEntry{"rmsnorm", &make_rms_norm_node}));
            SA_TRY(registry.add(NodeEntry{"groupnorm", &make_group_norm_node}));
            SA_TRY(registry.add(NodeEntry{"layerscale", &make_layer_scale_node}));
            SA_TRY(registry.add(NodeEntry{"droppath", &make_drop_path_node}));
            SA_TRY(registry.add(NodeEntry{"gated_ffn", &make_gated_feed_forward_node}));
            SA_TRY(registry.add(NodeEntry{"rotary_turn", &make_rotary_turn_node}));

            return Status();
        }

        Result<LayerStack> build_layer_stack(const NodeRegistry& registry,
                                             const Config::ModelSpec& model) noexcept
        {
            SA_FAIL_IF(!publishes_last_row_only(model), StatusCode::InvalidDescription,
                       "the model's 'outputs' publishes something other than the whole of its "
                       "last row; a LayerStack is a chain and yields its last layer. Build "
                       "this file with build_model.");

            LayerStack stack;

            Shape shape = model.input_shape;
            for (std::size_t i = 0; i < model.layers.size(); ++i)
            {
                const Config::LayerSpec& spec = model.layers[i];
                const std::string context =
                    "layer " + std::to_string(i) + " '" + spec.type + "'";

                SA_FAIL_IF(!reads_previous_row_only(spec, i), StatusCode::InvalidDescription,
                           "{} reads something other than the row before it; a LayerStack is "
                           "a chain. Build this file with build_model.",
                           context);

                const LayerEntry* const entry = registry.find_layer(spec.type);
                SA_FAIL_IF(entry == nullptr, StatusCode::InvalidDescription,
                           "unknown layer type '{}'; this build has: {}",
                           spec.type, list_layer_types(registry));

                SA_TRY_ASSIGN(std::unique_ptr<Layer> layer,
                              entry->make(shape, spec.attributes, context));

                // Invariant: the next factory receives this layer's per-sample output shape.
                shape = layer->output_shape();
                stack.push(std::move(layer));
            }

            return std::move(stack);
        }

    } // namespace NN
} // namespace SushiAI
