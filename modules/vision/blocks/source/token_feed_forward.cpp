/**************************************************************************/
/* token_feed_forward.cpp                                                 */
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
 * @file token_feed_forward.cpp
 * @brief Implements the construction and the trace of TokenFeedForward.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/blocks/token_feed_forward.hpp>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/builder.hpp>
#include "last_axis.hpp"
#include "transformer_attributes.hpp"

namespace SushiAI
{
    namespace Vision::Blocks
    {
        namespace
        {
            /** @brief Traces the two linear layers around a GELU. */
            [[nodiscard]] Result<Graph::ValueID> trace_gelu(TokenFeedForward& layer,
                                                            const NN::Trace& trace,
                                                            Graph::ValueID x)
            {
                SA_TRY_ASSIGN(const Graph::ValueID widened,
                              Detail::trace_last_axis(layer.fc1, trace, x));
                SA_TRY_ASSIGN(const Graph::ValueID active, trace.builder().gelu(widened));

                return Detail::trace_last_axis(layer.fc2, trace, active);
            }
        } // namespace

        TokenFeedForward::TokenFeedForward(std::int64_t dim, std::int64_t hidden,
                                           TokenFeedForwardKind kind_stated) noexcept
            : kind(kind_stated), gated(dim, hidden, true)
        {
            fc1 = NN::Linear{dim, hidden, true};
            fc1.weight_init = Detail::projection_init(false);
            fc2 = NN::Linear{hidden, dim, true};
            fc2.weight_init = Detail::projection_init(true);
            gated.gate.weight_init = Detail::projection_init(false);
            gated.up.weight_init = Detail::projection_init(false);
            gated.down.weight_init = Detail::projection_init(true);
        }

        Graph::ValueID TokenFeedForward::forward(const NN::Trace& trace, Graph::ValueID x) noexcept
        {
            if (kind == TokenFeedForwardKind::SwiGlu)
                return NN::trace_layer(gated, trace, x);

            return trace.value_or_fail(trace_gelu(*this, trace, x), x);
        }

        Result<Shape> TokenFeedForward::output_shape(const Shape& input) const noexcept
        {
            return input;
        }
    } // namespace Vision::Blocks
} // namespace SushiAI
