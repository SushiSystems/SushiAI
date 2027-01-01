/**************************************************************************/
/* convolution_channels.hpp                                               */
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
 * @file convolution_channels.hpp
 * @brief Declares what a precision policy asks of the channels of a convolution over an image.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/precision.hpp>

namespace SushiAI
{
    namespace Graph
    {
        namespace Detail
        {
            /** @brief Returns what PrecisionQuery::channel_factor holds for @p node. */
            [[nodiscard]] std::int64_t channel_factor_of(const Graph& graph, const Node& node);

            /**
             * @brief Returns whether @p low would slow the convolution of @p query down: HALF over
             *        channels the matrix units cannot load in whole runs.
             */
            [[nodiscard]] bool loses_matrix_units(const PrecisionQuery& query, DType low) noexcept;
        } // namespace Detail
    } // namespace Graph
} // namespace SushiAI
