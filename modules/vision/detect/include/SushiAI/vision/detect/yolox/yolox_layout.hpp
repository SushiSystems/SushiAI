/**************************************************************************/
/* yolox_layout.hpp                                                       */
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
 * @file yolox_layout.hpp
 * @brief Declares the grids, strides and class count a YOLOX head's port extents state.
 * @author Mustafa Garip
 * @see modules/vision/detect/README.md
 */

#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/result.hpp>

namespace SushiAI
{
    namespace Vision::Detect::Yolox
    {
        /** @brief Holds the `[N, H, W, C]` extents of the three ports of one head level. */
        struct YoloxPortExtents
        {
            std::array<std::int64_t, 4> classes{};    /**< One logit per class. */
            std::array<std::int64_t, 4> boxes{};      /**< Offsets, then log width and height. */
            std::array<std::int64_t, 4> objectness{}; /**< One logit. */
        };

        /** @brief Holds the grid of one level and the input pixels one of its cells covers. */
        struct YoloxGrid
        {
            std::int64_t height = 0; /**< Rows of the grid, H. */
            std::int64_t width = 0;  /**< Columns of the grid, W. */
            std::int64_t stride = 0; /**< Input pixels per cell, equal along H and W. */
        };

        /** @brief Holds what the ports of a head state about it. */
        struct YoloxLayout
        {
            std::vector<YoloxGrid> levels; /**< One grid per level, in the order given. */
            std::int64_t batch = 0;        /**< Images, N. */
            std::int64_t classes = 0;      /**< Class logits per cell. */
        };

        /**
         * @brief Derives the grids, the strides, the batch and the class count of a head.
         * @param image_height Rows of the model's input, in pixels.
         * @param image_width Columns of the model's input, in pixels.
         * @param levels The port extents of each level, finest first.
         * @return The layout, or InvalidDescription naming the level whose stride, channels,
         *         grid, batch or class count does not fit, or saying that there is no level.
         */
        [[nodiscard]] Result<YoloxLayout> derive_yolox_layout(
            std::int64_t image_height, std::int64_t image_width,
            SushiRuntime::span<const YoloxPortExtents> levels) noexcept;

    } // namespace Vision::Detect::Yolox
} // namespace SushiAI
