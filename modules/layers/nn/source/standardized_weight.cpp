/**************************************************************************/
/* standardized_weight.cpp                                                */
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
 * @file standardized_weight.cpp
 * @brief Implements weight standardisation in the traced graph.
 * @author Mustafa Garip
 */

#include "standardized_weight.hpp"

#include <SushiAI/dtype/dtype.hpp>

namespace SushiAI
{
    namespace NN
    {
        namespace Detail
        {
            namespace
            {
                /** @brief Holds what is added to a filter's variance before its root. */
                constexpr double K_EPSILON = 1e-5;
            } // namespace

            Graph::Traced trace_standardized_weight(const Graph::GraphBuilder& builder,
                                                    Graph::ValueID weight, const Shape& filters,
                                                    Graph::BroadcastSide side,
                                                    std::int64_t fan_in) noexcept
            {
                const DType dtype = builder.graph().value(weight).dtype;
                const DType working = dtype == DType::Half ? DType::Float32 : dtype;
                const double share = 1.0 / static_cast<double>(fan_in);

                const Graph::Traced held = builder.cast(weight, working);
                const Graph::Traced mean =
                    builder.scale(builder.sum_along(held, filters, side), share);
                const Graph::Traced centred = builder.broadcast_sub(held, mean, side);
                const Graph::Traced variance = builder.scale(
                    builder.sum_along(builder.mul(centred, centred), filters, side), share);
                const Graph::Traced deviation = builder.sqrt(
                    builder.add(variance, builder.constant_like(variance, K_EPSILON)));

                return builder.cast(builder.broadcast_div(centred, deviation, side), dtype);
            }
        } // namespace Detail
    } // namespace NN
} // namespace SushiAI
