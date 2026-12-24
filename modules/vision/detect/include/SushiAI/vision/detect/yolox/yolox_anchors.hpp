/**************************************************************************/
/* yolox_anchors.hpp                                                      */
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
 * @file yolox_anchors.hpp
 * @brief Declares the cells of every level of a YOLOX head, joined on one anchor axis.
 * @author Mustafa Garip
 * @see modules/vision/detect/README.md
 */

#pragma once

#include <cstdint>
#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/vision/detect/yolox/yolox_layout.hpp>

namespace SushiAI
{
    namespace Vision::Detect::Yolox
    {
        /** @brief Holds one row per cell, level by level, each level row by row. */
        struct YoloxAnchors
        {
            std::vector<float> grid;    /**< `[A, 2]` column then row of the cell, in cells. */
            std::vector<float> centres; /**< `[A, 2]` x then y of the cell's centre, pixels. */
            std::vector<float> strides; /**< `[A]` input pixels per cell. */
        };

        /**
         * @brief Returns the cells of @p levels in the order decode_yolox() writes its anchors.
         * @pre Every level holds positive extents and a positive stride.
         */
        [[nodiscard]] YoloxAnchors build_yolox_anchors(
            SushiRuntime::span<const YoloxGrid> levels) noexcept;

    } // namespace Vision::Detect::Yolox
} // namespace SushiAI
