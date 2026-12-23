/**************************************************************************/
/* rotary_embedding_2d.hpp                                                */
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
 * @file rotary_embedding_2d.hpp
 * @brief Declares RotaryEmbedding2D, the turn of patch tokens by their row and column.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <tuple>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/nn/trace.hpp>
#include <SushiAI/shape/shape.hpp>

namespace SushiAI
{
    namespace Vision::Blocks
    {
        /**
         * @brief Turns a [N, T, groups * d] token sequence by each patch's row and column.
         *
         * The first registers tokens keep their value; the other tokens fill a grid row by row.
         */
        struct RotaryEmbedding2D
        {
            std::int64_t registers = 0;  /**< Leading tokens that do not turn. */
            std::int64_t grid_width = 0; /**< Patches per row; 0 reads a square grid. */
            std::int64_t groups = 1;     /**< Parts of the width that turn alike. */

            /**
             * @brief Returns the patches per row of a @p tokens by @p dim_per_group layout.
             * @return InvalidDescription when the patch tokens do not fill a grid or the group
             *         width is not a multiple of four.
             */
            [[nodiscard]] Result<std::int64_t> columns_of(std::int64_t tokens,
                                                          std::int64_t dim_per_group) const
                noexcept;

            /** @brief Lists no state: the angles are host tables. */
            static constexpr auto fields() noexcept
            {
                return std::tuple<>{};
            }

            /** @brief Traces the turn; the trace fails when the grid or width does not fit. */
            Graph::ValueID forward(const NN::Trace& trace, Graph::ValueID x) noexcept;

            /** @brief Returns @p input, the shape the layer keeps. */
            Result<Shape> output_shape(const Shape& input) const noexcept;
        };

        static_assert(NN::TraceModule<RotaryEmbedding2D>,
                      "RotaryEmbedding2D must satisfy the TraceModule contract");
    } // namespace Vision::Blocks
} // namespace SushiAI
