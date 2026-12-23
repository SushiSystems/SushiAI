/**************************************************************************/
/* convnext_block.cpp                                                     */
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
 * @file convnext_block.cpp
 * @brief Implements the construction, the trace and the model-file row of ConvNeXtBlock.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/blocks/convnext_block.hpp>

#include <utility>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/builder.hpp>
#include "block_attributes.hpp"
#include "last_axis.hpp"
#include "transformer_attributes.hpp"

namespace SushiAI
{
    namespace Vision::Blocks
    {
        namespace
        {
            /** @brief Names the keys only a "convnext_block" row holds. */
            constexpr std::string_view K_HIDDEN_KEY = "hidden";
            constexpr std::string_view K_KERNEL_KEY = "kernel";
            constexpr std::string_view K_RESPONSE_NORM_KEY = "response_norm";

            /** @brief Lists every key a "convnext_block" row accepts. */
            constexpr std::string_view K_CONVNEXT_KEYS[] = {
                K_HIDDEN_KEY,          K_KERNEL_KEY,
                Detail::K_NORM_KEY,    K_RESPONSE_NORM_KEY,
                Detail::K_LAYER_SCALE_KEY, Detail::K_DROP_PATH_KEY};

            /** @brief Holds the inverted bottleneck's width over the block's. */
            constexpr std::int64_t K_EXPANSION = 4;

            /** @brief Holds the side of the depthwise window of a row that states none. */
            constexpr std::int64_t K_DEFAULT_KERNEL = 7;

            /** @brief Traces the branch, or returns why @p x does not fit. */
            [[nodiscard]] Result<Graph::ValueID> trace_branch(ConvNeXtBlock& block,
                                                              const NN::Trace& trace,
                                                              Graph::ValueID x)
            {
                const Graph::GraphBuilder& builder = trace.builder();
                const Graph::ValueID mixed = NN::trace_layer(block.dwconv, trace, x);
                const Graph::ValueID normalised = NN::trace_layer(block.norm, trace, mixed);
                SA_TRY(trace.status());
                SA_TRY_ASSIGN(const Graph::ValueID widened,
                              Detail::trace_last_axis(block.pwconv1, trace, normalised));
                SA_TRY_ASSIGN(Graph::ValueID active, builder.gelu(widened));
                if (block.response_norm)
                {
                    active = NN::trace_layer(block.grn, trace, active);
                    SA_TRY(trace.status());
                }
                SA_TRY_ASSIGN(const Graph::ValueID narrowed,
                              Detail::trace_last_axis(block.pwconv2, trace, active));
                const Graph::ValueID scaled = NN::trace_layer(block.gamma, trace, narrowed);
                const Graph::ValueID kept = NN::trace_layer(block.drop_path, trace, scaled);
                SA_TRY(trace.status());
                SA_TRY_ASSIGN(const Graph::ValueID output, builder.add(x, kept));

                return output;
            }

            /** @brief Reads the options of a row whose input is @p input. */
            [[nodiscard]] Result<ConvNeXtBlockOptions> read_options(
                const Config::Value& attributes, std::string_view context, const Shape& input)
            {
                ConvNeXtBlockOptions options;
                options.channels = input[2];
                SA_TRY_ASSIGN(options.hidden,
                              Detail::read_positive_int_or(attributes, K_HIDDEN_KEY, context,
                                                           input[2] * K_EXPANSION));
                SA_TRY_ASSIGN(options.kernel,
                              Detail::read_positive_int_or(attributes, K_KERNEL_KEY, context,
                                                           K_DEFAULT_KERNEL));
                SA_FAIL_IF(options.kernel % 2 == 0, StatusCode::InvalidDescription,
                           "{} '{}' must be odd, but it is {}", context, K_KERNEL_KEY,
                           options.kernel);
                SA_TRY_ASSIGN(options.norm, Detail::read_norm_kind(attributes, context));
                SA_TRY_ASSIGN(options.response_norm,
                              Detail::read_bool_or(attributes, K_RESPONSE_NORM_KEY, context,
                                                   false));
                SA_TRY_ASSIGN(options.layer_scale,
                              Detail::read_real_or(attributes, Detail::K_LAYER_SCALE_KEY, context,
                                                   K_CONVNEXT_LAYER_SCALE));
                SA_TRY_ASSIGN(options.drop_path, Detail::read_drop_rate(attributes, context));

                return options;
            }
        } // namespace

        ConvNeXtBlock::ConvNeXtBlock(const ConvNeXtBlockOptions& options) noexcept
            : norm(options.channels, options.norm), response_norm(options.response_norm)
        {
            dwconv = NN::Conv2d::same_padded(options.channels, options.channels, options.kernel, 1);
            dwconv.groups = options.channels;
            dwconv.use_bias = true;
            pwconv1 = NN::Linear{options.channels, options.hidden, true};
            pwconv1.weight_init = Detail::projection_init(false);
            grn.channels = options.hidden;
            pwconv2 = NN::Linear{options.hidden, options.channels, true};
            pwconv2.weight_init = Detail::projection_init(true);
            gamma.dim = options.channels;
            gamma.init_value = options.layer_scale;
            drop_path.rate = options.drop_path;
        }

        Graph::ValueID ConvNeXtBlock::forward(const NN::Trace& trace, Graph::ValueID x) noexcept
        {
            return trace.value_or_fail(trace_branch(*this, trace, x), x);
        }

        Result<Shape> ConvNeXtBlock::output_shape(const Shape& input) const noexcept
        {
            SA_FAIL_IF(input.rank() != 3 || input[2] != dwconv.in_channels,
                       StatusCode::InvalidDescription,
                       "ConvNeXtBlock needs a [H, W, {}] sample; got {}", dwconv.in_channels,
                       input.to_string());

            return input;
        }

        Result<std::unique_ptr<NN::Node>> make_convnext_block_node(
            NN::ShapeSpan inputs, const Config::Value& attributes,
            std::string_view context) noexcept
        {
            SA_TRY(Detail::reject_unknown_keys(attributes, Detail::KeySpan(K_CONVNEXT_KEYS),
                                               context));
            SA_TRY_ASSIGN(const Shape input, Detail::read_feature_map(inputs, context));
            SA_TRY_ASSIGN(const ConvNeXtBlockOptions options,
                          read_options(attributes, context, input));

            return Detail::wrap_block(ConvNeXtBlock(options), input);
        }
    } // namespace Vision::Blocks
} // namespace SushiAI
