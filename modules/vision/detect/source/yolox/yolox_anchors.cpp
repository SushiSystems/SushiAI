/**************************************************************************/
/* yolox_anchors.cpp                                                      */
/**************************************************************************/
/*                          This file is part of:                         */
/*                                 SushiAI                                */
/*                 https://github.com/SushiSystems/SushiAI                */
/*                         https://sushisystems.io                        */
/**************************************************************************/
/* Copyright (c) 2026-present Mustafa Garip & Sushi Systems               */
/* Adapted from YOLOX 0.3.0, yolox/models/yolo_head.py:                   */
/* Copyright (c) Megvii Inc. All rights reserved.                         */
/* YOLOX is licensed under the Apache License, Version 2.0.               */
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
 * @brief Implements the joined cells of a YOLOX head.
 * @author Mustafa Garip
 * @see modules/vision/detect/README.md
 */

#include <SushiAI/vision/detect/yolox/yolox_anchors.hpp>

namespace SushiAI
{
    namespace Vision::Detect::Yolox
    {
        YoloxAnchors build_yolox_anchors(SushiRuntime::span<const YoloxGrid> levels) noexcept
        {
            YoloxAnchors anchors;
            for (const YoloxGrid& level : levels)
            {
                const float stride = static_cast<float>(level.stride);
                for (std::int64_t row = 0; row < level.height; ++row)
                {
                    for (std::int64_t column = 0; column < level.width; ++column)
                    {
                        const float x = static_cast<float>(column);
                        const float y = static_cast<float>(row);
                        anchors.grid.push_back(x);
                        anchors.grid.push_back(y);
                        anchors.centres.push_back((x + 0.5f) * stride);
                        anchors.centres.push_back((y + 0.5f) * stride);
                        anchors.strides.push_back(stride);
                    }
                }
            }
            return anchors;
        }

    } // namespace Vision::Detect::Yolox
} // namespace SushiAI
