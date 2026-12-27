/**************************************************************************/
/* box_coding.cpp                                                         */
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
 * @file box_coding.cpp
 * @brief Implements the coding between boxes and the four distances from an anchor point.
 * @author Mustafa Garip
 * @see modules/vision/detect/include/SushiAI/vision/detect/free/box_coding.md
 */

#include <SushiAI/vision/detect/free/box_coding.hpp>

#include <cstddef>

#include <SushiAI/failure/check.hpp>
#include <SushiAI/vision/detect/box_format.hpp>
#include <SushiAI/vision/detect/free/anchors.hpp>

namespace SushiAI
{
    namespace Vision::Detect::Free
    {
        namespace
        {
            /**
             * @brief Calls @p convert with every row of @p rows, the row of @p converted at the
             *        same place and the @p width values of @p per_anchor its anchor owns.
             */
            template<typename Convert>
            void for_each_row(SushiRuntime::span<const float> rows,
                              SushiRuntime::span<const float> per_anchor, std::size_t width,
                              SushiRuntime::span<float> converted, const Convert& convert) noexcept
            {
                const std::size_t anchors = per_anchor.size() / width;
                SA_FATAL_IF(anchors == 0 || per_anchor.size() % width != 0
                                || rows.size() % (anchors * K_BOX_VALUES) != 0
                                || converted.size() != rows.size(),
                            "a box coding reads and writes [B, {}, 4] values for {} anchors; got "
                            "{} and {} values",
                            anchors, anchors, rows.size(), converted.size());

                std::size_t at = 0;
                while (at < rows.size())
                    for (std::size_t anchor = 0; anchor < anchors; ++anchor, at += K_BOX_VALUES)
                        convert(rows.data() + at, per_anchor.data() + anchor * width,
                                converted.data() + at);
            }
        } // namespace

        void decode_xyxy(SushiRuntime::span<const float> distances,
                         SushiRuntime::span<const float> anchor_points,
                         SushiRuntime::span<float> boxes) noexcept
        {
            for_each_row(distances, anchor_points, K_POINT_VALUES, boxes,
                         [](const float* distance, const float* point, float* box)
            {
                for (std::size_t axis = 0; axis < K_POINT_VALUES; ++axis)
                {
                    box[axis] = point[axis] - distance[axis];
                    box[axis + 2] = point[axis] + distance[axis + 2];
                }
            });
        }

        void decode_xywh(SushiRuntime::span<const float> distances,
                         SushiRuntime::span<const float> anchor_points,
                         SushiRuntime::span<float> boxes) noexcept
        {
            decode_xyxy(distances, anchor_points, boxes);
            xyxy_to_xywh(boxes, boxes);
        }

        void encode_distances(SushiRuntime::span<const float> anchor_points,
                              SushiRuntime::span<const float> boxes,
                              SushiRuntime::span<float> distances) noexcept
        {
            for_each_row(boxes, anchor_points, K_POINT_VALUES, distances,
                         [](const float* box, const float* point, float* distance)
            {
                for (std::size_t axis = 0; axis < K_POINT_VALUES; ++axis)
                {
                    distance[axis] = point[axis] - box[axis];
                    distance[axis + 2] = box[axis + 2] - point[axis];
                }
            });
        }

        void scale_boxes(SushiRuntime::span<const float> boxes,
                         SushiRuntime::span<const float> strides,
                         SushiRuntime::span<float> scaled) noexcept
        {
            for_each_row(boxes, strides, 1, scaled,
                         [](const float* box, const float* stride, float* pixels)
            {
                for (std::size_t value = 0; value < K_BOX_VALUES; ++value)
                    pixels[value] = box[value] * *stride;
            });
        }

    } // namespace Vision::Detect::Free
} // namespace SushiAI
