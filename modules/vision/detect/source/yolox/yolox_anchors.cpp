/**************************************************************************/
/* yolox_anchors.cpp                                                      */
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
 * @file yolox_anchors.cpp
 * @brief Implements the joined cells of the levels of a YOLOX head.
 * @author Mustafa Garip
 * @see modules/vision/detect/README.md
 */

#include <SushiAI/vision/detect/yolox/yolox_anchors.hpp>

#include <cstddef>

#include <SushiAI/failure/check.hpp>

namespace SushiAI
{
    namespace Vision::Detect::Yolox
    {
        namespace
        {
            /** @brief Holds the distance from a cell's corner to its centre, in cells. */
            constexpr float K_HALF_CELL = 0.5f;

            /** @brief Returns the cells of every level; stops the process on an empty one. */
            [[nodiscard]] std::size_t count_cells(
                SushiRuntime::span<const YoloxGrid> levels) noexcept
            {
                std::size_t cells = 0;
                for (const YoloxGrid& level : levels)
                {
                    SA_FATAL_IF(level.height < 1 || level.width < 1 || level.stride < 1,
                                "build_yolox_anchors: a level of {} by {} cells and stride {}; "
                                "each must be above 0",
                                level.height, level.width, level.stride);
                    cells += static_cast<std::size_t>(level.height * level.width);
                }

                return cells;
            }
        } // namespace

        YoloxAnchors build_yolox_anchors(SushiRuntime::span<const YoloxGrid> levels) noexcept
        {
            const std::size_t cells = count_cells(levels);

            YoloxAnchors anchors;
            anchors.grid.reserve(2 * cells);
            anchors.centres.reserve(2 * cells);
            anchors.strides.reserve(cells);

            for (const YoloxGrid& level : levels)
            {
                const auto stride = static_cast<float>(level.stride);
                for (std::int64_t row = 0; row < level.height; ++row)
                {
                    for (std::int64_t column = 0; column < level.width; ++column)
                    {
                        const auto x = static_cast<float>(column);
                        const auto y = static_cast<float>(row);
                        anchors.grid.insert(anchors.grid.end(), {x, y});
                        anchors.centres.insert(
                            anchors.centres.end(),
                            {(x + K_HALF_CELL) * stride, (y + K_HALF_CELL) * stride});
                        anchors.strides.push_back(stride);
                    }
                }
            }

            return anchors;
        }

    } // namespace Vision::Detect::Yolox
} // namespace SushiAI
