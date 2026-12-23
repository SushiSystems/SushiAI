/**************************************************************************/
/* global_response_norm.cpp                                               */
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
 * @file global_response_norm.cpp
 * @brief Implements the trace and the shape rule of GlobalResponseNorm.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/blocks/global_response_norm.hpp>

#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/builder.hpp>
#include "sample_channels.hpp"

namespace SushiAI
{
    namespace Vision::Blocks
    {
        namespace
        {
            /**
             * @brief Returns the [N, C] ratio of each channel's norm to the mean norm of the
             *        [N, C, H * W] @p maps.
             */
            [[nodiscard]] Result<Graph::ValueID> response_ratio(const Graph::GraphBuilder& builder,
                                                                Graph::ValueID maps,
                                                                const Shape& shape)
            {
                const std::int64_t batch = shape[0];
                const std::int64_t channels = shape[3];
                const Shape per_channel{batch, channels};
                const Graph::Traced squared = builder.mul(maps, maps);
                const Graph::Traced energy =
                    builder.sum_along(squared, per_channel, Graph::BroadcastSide::Leading);
                const Graph::Traced norm = builder.sqrt(
                    builder.add(energy, builder.constant_like(energy, K_RESPONSE_NORM_EPSILON)));
                const Graph::Traced mean = builder.scale(
                    builder.sum_along(norm, Shape{batch}, Graph::BroadcastSide::Leading),
                    1.0 / static_cast<double>(channels));
                const Graph::Traced divisor = builder.add(
                    mean, builder.constant_like(mean, K_RESPONSE_NORM_EPSILON));
                SA_TRY_ASSIGN(const Graph::ValueID ratio,
                              builder.broadcast_div(norm, divisor,
                                                    Graph::BroadcastSide::Leading));

                return ratio;
            }

            /** @brief Traces the normalisation, or returns why @p x does not fit. */
            [[nodiscard]] Result<Graph::ValueID> trace_response(GlobalResponseNorm& layer,
                                                                const NN::Trace& trace,
                                                                Graph::ValueID x)
            {
                const Graph::GraphBuilder& builder = trace.builder();

                // Held by value: every emission below grows the value table.
                const Shape shape = builder.graph().value(x).shape;
                const DType dtype = builder.graph().value(x).dtype;
                SA_FAIL_IF(shape.rank() != 4 || shape[3] != layer.channels || layer.channels <= 0,
                           StatusCode::InvalidDescription,
                           "GlobalResponseNorm needs a [N, H, W, {}] input; got {}",
                           layer.channels, shape.to_string());

                const Shape per_channel{layer.channels};
                SA_TRY_ASSIGN(const Graph::ValueID gain,
                              layer.weight.declare(builder, per_channel, NN::ParameterRole::Scale,
                                                   NN::ParameterInit::constant_value(0.0),
                                                   layer.channels, layer.channels, "weight",
                                                   dtype));
                SA_TRY_ASSIGN(const Graph::ValueID shift,
                              layer.bias.declare(builder, per_channel, NN::ParameterRole::Bias,
                                                 layer.channels, layer.channels, "bias", dtype));

                SA_TRY_ASSIGN(const Graph::ValueID columns,
                              builder.transpose(x, SushiRuntime::span<const std::int64_t>(
                                                       Detail::K_CHANNELS_FIRST.data(),
                                                       Detail::K_CHANNELS_FIRST.size())));
                SA_TRY_ASSIGN(const Graph::ValueID maps,
                              builder.reshape(columns, Shape{shape[0], shape[3],
                                                             shape[1] * shape[2]}));
                SA_TRY_ASSIGN(const Graph::ValueID ratio, response_ratio(builder, maps, shape));
                SA_TRY_ASSIGN(const Graph::ValueID weighted,
                              Detail::scale_sample_channels(builder, x, ratio));
                SA_TRY_ASSIGN(const Graph::ValueID gained,
                              builder.broadcast_mul(weighted, gain,
                                                    Graph::BroadcastSide::Trailing));
                SA_TRY_ASSIGN(const Graph::ValueID shifted,
                              builder.broadcast_add(gained, shift,
                                                    Graph::BroadcastSide::Trailing));
                SA_TRY_ASSIGN(const Graph::ValueID output, builder.add(shifted, x));

                return output;
            }
        } // namespace

        Graph::ValueID GlobalResponseNorm::forward(const NN::Trace& trace,
                                                   Graph::ValueID x) noexcept
        {
            return trace.value_or_fail(trace_response(*this, trace, x), x);
        }

        Result<Shape> GlobalResponseNorm::output_shape(const Shape& input) const noexcept
        {
            return input;
        }
    } // namespace Vision::Blocks
} // namespace SushiAI
