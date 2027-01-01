/**************************************************************************/
/* convolution_channels.cpp                                               */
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
 * @file convolution_channels.cpp
 * @brief Implements what a precision policy asks of the channels of a convolution over an image.
 * @author Mustafa Garip
 */

#include "convolution_channels.hpp"

#include <numeric>
#include <SushiAI/ops/ops.hpp>

namespace SushiAI
{
    namespace Graph
    {
        namespace Detail
        {
            namespace
            {
                /** @brief Holds the HALF elements one load of the matrix units reads. */
                constexpr std::int64_t K_MATRIX_LOAD = 8;

                /** @brief Returns whether @p op is a convolution that reads an image forward. */
                [[nodiscard]] bool reads_forward(OpID op) noexcept
                {
                    return op == Ops::K_CONVOLUTION.id || op == Ops::K_CONVOLUTION_SILU.id
                        || op == Ops::K_CONVOLUTION_MISH.id
                        || op == Ops::K_CONVOLUTION_LEAKY_RELU.id;
                }
            } // namespace

            std::int64_t channel_factor_of(const Graph& graph, const Node& node)
            {
                if (reads_forward(node.op))
                    return graph.value(node.inputs[0]).shape[3];

                // A gradient reads the output's gradient too, whose channels are the filters.
                if (node.op == Ops::K_CONVOLUTION_BACKWARD_INPUT.id)
                    return std::gcd(graph.value(node.outputs[0]).shape[3],
                                    graph.value(node.inputs[1]).shape[0]);

                if (node.op == Ops::K_CONVOLUTION_BACKWARD_WEIGHT.id)
                    return std::gcd(graph.value(node.inputs[1]).shape[3],
                                    graph.value(node.outputs[0]).shape[0]);

                return 0;
            }

            bool loses_matrix_units(const PrecisionQuery& query, DType low) noexcept
            {
                return low == DType::Half && query.channel_factor % K_MATRIX_LOAD != 0;
            }
        } // namespace Detail
    } // namespace Graph
} // namespace SushiAI
