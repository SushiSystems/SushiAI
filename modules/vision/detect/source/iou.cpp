/**************************************************************************/
/* iou.cpp                                                                */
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
 * @file iou.cpp
 * @brief Implements the IoU and the complete IoU of corner boxes.
 * @author Mustafa Garip
 * @see modules/vision/detect/include/SushiAI/vision/detect/iou.md
 */

#include <SushiAI/vision/detect/iou.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>

#include <SushiAI/failure/check.hpp>
#include <SushiAI/vision/detect/box_format.hpp>

namespace SushiAI
{
    namespace Vision::Detect
    {
        namespace
        {
            /** @brief Holds 4 / pi^2, which scales a squared angle gap of at most pi / 2 to 1. */
            constexpr float K_ANGLE_SCALE = 0.405284734569351f;

            /** @brief Holds the extent of two boxes along one axis. */
            struct AxisPair
            {
                float first = 0.0f;  /**< The side of the first box. */
                float second = 0.0f; /**< The side of the second box. */
                float shared = 0.0f; /**< The length both cover, 0 when they are apart. */
                float hull = 0.0f;   /**< The length from the lowest corner to the highest. */
                float shift = 0.0f;  /**< The distance between the two centres. */
            };

            /** @brief Returns the extents of two boxes along @p axis, 0 for x and 1 for y. */
            [[nodiscard]] AxisPair measure_axis(const float* box1, const float* box2,
                                                std::size_t axis) noexcept
            {
                const float low1 = box1[axis];
                const float low2 = box2[axis];
                const float high1 = box1[axis + 2];
                const float high2 = box2[axis + 2];

                AxisPair pair;
                pair.first = high1 - low1;
                pair.second = high2 - low2;
                pair.shared = std::max(0.0f, std::min(high1, high2) - std::max(low1, low2));
                pair.hull = std::max(high1, high2) - std::min(low1, low2);
                pair.shift = 0.5f * ((low2 + high2) - (low1 + high1));
                return pair;
            }

            /** @brief Returns @p part over @p whole, a @p whole below K_IOU_EPS taken as that. */
            [[nodiscard]] float ratio(float part, float whole) noexcept
            {
                return part / std::max(whole, K_IOU_EPS);
            }

            /** @brief Returns the shared area over the area the boxes cover together. */
            [[nodiscard]] float overlap_ratio(const AxisPair& x, const AxisPair& y) noexcept
            {
                const float shared = x.shared * y.shared;
                const float areas = x.first * y.first + x.second * y.second;

                return ratio(shared, areas - shared);
            }

            /** @brief Returns the IoU of the four values at @p box1 and at @p box2. */
            [[nodiscard]] float iou_of(const float* box1, const float* box2) noexcept
            {
                return overlap_ratio(measure_axis(box1, box2, 0), measure_axis(box1, box2, 1));
            }

            /**
             * @brief Returns the complete IoU of the four values at @p box1 and at @p box2: the
             *        IoU less the centre term and the weighted aspect term of Zheng et al. (2020).
             */
            [[nodiscard]] float complete_iou_of(const float* box1, const float* box2) noexcept
            {
                const AxisPair x = measure_axis(box1, box2, 0);
                const AxisPair y = measure_axis(box1, box2, 1);
                const float iou = overlap_ratio(x, y);
                const float centre_term = ratio(x.shift * x.shift + y.shift * y.shift,
                                                x.hull * x.hull + y.hull * y.hull);

                const float angle_gap = std::atan(ratio(x.second, y.second))
                                      - std::atan(ratio(x.first, y.first));
                const float aspect = K_ANGLE_SCALE * angle_gap * angle_gap;
                const float aspect_weight = ratio(aspect, (1.0f - iou) + aspect);

                return iou - centre_term - aspect_weight * aspect;
            }

            /** @brief Writes @p measure of row i of both arrays to row i of @p measured. */
            template<typename Measure>
            void measure_rows(SushiRuntime::span<const float> boxes1,
                              SushiRuntime::span<const float> boxes2,
                              SushiRuntime::span<float> measured, const Measure& measure) noexcept
            {
                SA_FATAL_IF(boxes1.size() != boxes2.size()
                                || boxes1.size() != measured.size() * K_BOX_VALUES,
                            "an elementwise IoU reads [N, 4] and [N, 4] into [N]; got {}, {} "
                            "and {} values",
                            boxes1.size(), boxes2.size(), measured.size());

                for (std::size_t row = 0; row < measured.size(); ++row)
                {
                    const std::size_t at = row * K_BOX_VALUES;
                    measured[row] = measure(boxes1.data() + at, boxes2.data() + at);
                }
            }
        } // namespace

        float intersection_over_union(SushiRuntime::span<const float> box1,
                                      SushiRuntime::span<const float> box2) noexcept
        {
            return iou_of(box1.data(), box2.data());
        }

        float complete_iou(SushiRuntime::span<const float> box1,
                           SushiRuntime::span<const float> box2) noexcept
        {
            return complete_iou_of(box1.data(), box2.data());
        }

        void elementwise_iou(SushiRuntime::span<const float> boxes1,
                             SushiRuntime::span<const float> boxes2,
                             SushiRuntime::span<float> ious) noexcept
        {
            measure_rows(boxes1, boxes2, ious, iou_of);
        }

        void elementwise_complete_iou(SushiRuntime::span<const float> boxes1,
                                      SushiRuntime::span<const float> boxes2,
                                      SushiRuntime::span<float> ious) noexcept
        {
            measure_rows(boxes1, boxes2, ious, complete_iou_of);
        }

        void pairwise_iou(SushiRuntime::span<const float> boxes1,
                          SushiRuntime::span<const float> boxes2,
                          SushiRuntime::span<float> ious) noexcept
        {
            const std::size_t rows = boxes1.size() / K_BOX_VALUES;
            const std::size_t columns = boxes2.size() / K_BOX_VALUES;
            SA_FATAL_IF(boxes1.size() % K_BOX_VALUES != 0 || boxes2.size() % K_BOX_VALUES != 0
                            || ious.size() != rows * columns,
                        "a pairwise IoU reads [N, 4] and [M, 4] into [N, M]; got {}, {} and {} "
                        "values",
                        boxes1.size(), boxes2.size(), ious.size());

            for (std::size_t row = 0; row < rows; ++row)
                for (std::size_t column = 0; column < columns; ++column)
                    ious[row * columns + column] = iou_of(boxes1.data() + row * K_BOX_VALUES,
                                                          boxes2.data() + column * K_BOX_VALUES);
        }

    } // namespace Vision::Detect
} // namespace SushiAI
