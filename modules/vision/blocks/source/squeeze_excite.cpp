/**************************************************************************/
/* squeeze_excite.cpp                                                     */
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
 * @file squeeze_excite.cpp
 * @brief Implements the trace, the shape rule and the model-file row of SqueezeExcite.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/blocks/squeeze_excite.hpp>

#include <algorithm>
#include <utility>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/builder.hpp>
#include "block_attributes.hpp"
#include "last_axis.hpp"
#include "sample_channels.hpp"

namespace SushiAI
{
    namespace Vision::Blocks
    {
        namespace
        {
            /** @brief Names the key of a row's channels over its squeezed width. */
            constexpr std::string_view K_REDUCTION_KEY = "reduction";

            /** @brief Lists every key a "squeeze_excite" row accepts. */
            constexpr std::string_view K_SQUEEZE_EXCITE_KEYS[] = {K_REDUCTION_KEY};

            /** @brief Holds the reduction of the squeeze-and-excitation paper. */
            constexpr std::int64_t K_DEFAULT_REDUCTION = 16;

            /** @brief Traces the gate, or returns why @p x does not fit. */
            [[nodiscard]] Result<Graph::ValueID> trace_gate(SqueezeExcite& block,
                                                            const NN::Trace& trace,
                                                            Graph::ValueID x)
            {
                const Graph::GraphBuilder& builder = trace.builder();
                SA_TRY_ASSIGN(const Graph::ValueID pooled, builder.spatial_mean(x));
                SA_TRY_ASSIGN(const Graph::ValueID squeezed,
                              Detail::trace_last_axis(block.reduce, trace, pooled));
                SA_TRY_ASSIGN(const Graph::ValueID active, builder.relu(squeezed));
                SA_TRY_ASSIGN(const Graph::ValueID widened,
                              Detail::trace_last_axis(block.expand, trace, active));
                SA_TRY_ASSIGN(const Graph::ValueID gate, builder.sigmoid(widened));

                return Detail::scale_sample_channels(builder, x, gate);
            }
        } // namespace

        SqueezeExcite::SqueezeExcite(std::int64_t channels, std::int64_t squeezed) noexcept
            : reduce{channels, squeezed, true}, expand{squeezed, channels, true}
        {

        }

        Graph::ValueID SqueezeExcite::forward(const NN::Trace& trace, Graph::ValueID x) noexcept
        {
            return trace.value_or_fail(trace_gate(*this, trace, x), x);
        }

        Result<Shape> SqueezeExcite::output_shape(const Shape& input) const noexcept
        {
            SA_FAIL_IF(input.rank() != 3 || input[2] != reduce.in_features,
                       StatusCode::InvalidDescription,
                       "SqueezeExcite needs a [H, W, {}] sample; got {}", reduce.in_features,
                       input.to_string());

            return input;
        }

        Result<std::unique_ptr<NN::Node>> make_squeeze_excite_node(
            NN::ShapeSpan inputs, const Config::Value& attributes,
            std::string_view context) noexcept
        {
            SA_TRY(Detail::reject_unknown_keys(attributes, Detail::KeySpan(K_SQUEEZE_EXCITE_KEYS),
                                               context));
            SA_TRY_ASSIGN(const Shape input, Detail::read_feature_map(inputs, context));
            SA_TRY_ASSIGN(const std::int64_t reduction,
                          Detail::read_positive_int_or(attributes, K_REDUCTION_KEY, context,
                                                       K_DEFAULT_REDUCTION));

            const std::int64_t squeezed = std::max<std::int64_t>(1, input[2] / reduction);

            return Detail::wrap_block(SqueezeExcite(input[2], squeezed), input);
        }
    } // namespace Vision::Blocks
} // namespace SushiAI
