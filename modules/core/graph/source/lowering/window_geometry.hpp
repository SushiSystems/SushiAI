/**************************************************************************/
/* window_geometry.hpp                                                    */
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
 * @file window_geometry.hpp
 * @brief Declares how the lowering rows read a sliding window from a node's attribute slots.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <SushiBLAS/geometry/spatial_geometry.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/lowering/context.hpp>

namespace SushiAI
{
    namespace Graph
    {
        namespace Detail
        {
            /** @brief Holds the rows and columns of windows of an output. */
            struct WindowCounts
            {
                std::int64_t height = 0; /**< Rows of windows. */
                std::int64_t width = 0;  /**< Columns of windows. */
            };

            /** @brief Returns the window that slots 0 to 7 of @p node describe. */
            [[nodiscard]] inline SushiBLAS::Spatial::ConvGeometry blas_geometry_of(
                const Node& node) noexcept
            {
                SushiBLAS::Spatial::ConvGeometry g;
                g.kernel_h   = static_cast<std::int64_t>(node.attributes.get(0));
                g.kernel_w   = static_cast<std::int64_t>(node.attributes.get(1));
                g.stride_h   = static_cast<std::int64_t>(node.attributes.get(2));
                g.stride_w   = static_cast<std::int64_t>(node.attributes.get(3));
                g.dilation_h = static_cast<std::int64_t>(node.attributes.get(4));
                g.dilation_w = static_cast<std::int64_t>(node.attributes.get(5));
                g.pad_top    = static_cast<std::int64_t>(node.attributes.get(6));
                g.pad_left   = static_cast<std::int64_t>(node.attributes.get(7));
                return g;
            }

            /** @brief Returns the window grid in slots 8 and 9; an extent below 1 is fatal. */
            [[nodiscard]] inline WindowCounts window_counts_of(const LoweringContext& context)
            {
                const Node& node = context.node();
                const WindowCounts counts{static_cast<std::int64_t>(node.attributes.get(8)),
                                          static_cast<std::int64_t>(node.attributes.get(9))};

                SA_FATAL_IF(counts.height <= 0 || counts.width <= 0,
                            "{} (node {}) carries a {}x{} window grid; its emitter did "
                            "not write the output extents into attribute slots 8 and 9",
                            context.name(), context.id(), counts.height, counts.width);
                return counts;
            }
        } // namespace Detail
    } // namespace Graph
} // namespace SushiAI
