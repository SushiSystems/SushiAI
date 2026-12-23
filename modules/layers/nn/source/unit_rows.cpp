/**************************************************************************/
/* unit_rows.cpp                                                          */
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
 * @file unit_rows.cpp
 * @brief Implements unit_rows with a floor on the squared length.
 * @author Mustafa Garip
 */

#include <SushiAI/nn/unit_rows.hpp>

#include <SushiAI/graph/builder.hpp>
#include <SushiAI/shape/shape.hpp>

namespace SushiAI
{
    namespace NN
    {
        namespace
        {
            /** @brief The smallest squared length a row is divided by. */
            constexpr double K_SMALLEST_SQUARED_NORM = 1e-12;
        } // namespace

        Graph::Traced unit_rows(const Graph::GraphBuilder& builder, const Graph::Traced& x,
                                std::int64_t rows) noexcept
        {
            const Graph::Traced summed = builder.sum_along(
                builder.mul(x, x), Shape{rows}, Graph::BroadcastSide::Leading);
            const Graph::Traced length = builder.sqrt(builder.maximum(
                summed, builder.constant_like(summed, K_SMALLEST_SQUARED_NORM)));

            return builder.broadcast_div(x, length, Graph::BroadcastSide::Leading);
        }
    } // namespace NN
} // namespace SushiAI
