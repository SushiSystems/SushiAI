/**************************************************************************/
/* standardized_weight.hpp                                                */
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
 * @file standardized_weight.hpp
 * @brief Declares the trace of a convolution weight standardised filter by filter.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/shape/shape.hpp>

namespace SushiAI
{
    namespace NN
    {
        namespace Detail
        {
            /**
             * @brief Traces @p weight with each filter at zero mean and unit deviation.
             *
             * @param filters The extents that count the filters, on the @p side of the weight.
             * @param fan_in The elements of one filter.
             * @return The standardised weight in the type of @p weight.
             */
            [[nodiscard]] Graph::Traced trace_standardized_weight(
                const Graph::GraphBuilder& builder, Graph::ValueID weight, const Shape& filters,
                Graph::BroadcastSide side, std::int64_t fan_in) noexcept;
        } // namespace Detail
    } // namespace NN
} // namespace SushiAI
