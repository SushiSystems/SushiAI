/**************************************************************************/
/* anchors.cpp                                                            */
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
 * @file anchors.cpp
 * @brief Implements the anchor points of a list of feature levels.
 * @author Mustafa Garip
 * @see modules/vision/detect/include/SushiAI/vision/detect/free/anchors.md
 */

#include <SushiAI/vision/detect/free/anchors.hpp>

#include <SushiAI/failure/check.hpp>

namespace SushiAI
{
    namespace Vision::Detect::Free
    {
        Result<std::int64_t> count_anchors(
            SushiRuntime::span<const FeatureLevel> levels) noexcept
        {
            std::int64_t anchors = 0;
            for (const FeatureLevel& level : levels)
            {
                SA_FAIL_IF(level.height < 1 || level.width < 1 || !(level.stride > 0.0f),
                           StatusCode::InvalidDescription,
                           "a feature level needs positive extents and a positive stride; got "
                           "height {}, width {} and stride {}",
                           level.height, level.width, level.stride);
                anchors += level.height * level.width;
            }
            return anchors;
        }

        Status make_anchors(SushiRuntime::span<const FeatureLevel> levels,
                            SushiRuntime::span<float> points,
                            SushiRuntime::span<float> strides) noexcept
        {
            SA_TRY_ASSIGN(const std::int64_t anchors, count_anchors(levels));
            const std::size_t count = static_cast<std::size_t>(anchors);
            SA_FAIL_IF(points.size() != count * K_POINT_VALUES || strides.size() != count,
                       StatusCode::InvalidDescription,
                       "{} anchors take {} point values and {} strides; got {} and {}", count,
                       count * K_POINT_VALUES, count, points.size(), strides.size());

            std::size_t anchor = 0;
            for (const FeatureLevel& level : levels)
            {
                const std::int64_t cells = level.height * level.width;
                for (std::int64_t cell = 0; cell < cells; ++cell, ++anchor)
                {
                    float* const point = points.data() + anchor * K_POINT_VALUES;
                    point[0] = static_cast<float>(cell % level.width) + K_GRID_CELL_OFFSET;
                    point[1] = static_cast<float>(cell / level.width) + K_GRID_CELL_OFFSET;
                    strides[anchor] = level.stride;
                }
            }
            return Status();
        }

        Status check_scale_sizes(std::size_t points, std::size_t strides,
                                 std::size_t scaled) noexcept
        {
            SA_FAIL_IF(points != strides * K_POINT_VALUES || scaled != points,
                       StatusCode::InvalidDescription,
                       "scaling reads [A, 2] points and [A] strides into [A, 2]; got {}, {} and {} "
                       "values",
                       points, strides, scaled);
            return Status();
        }

        void scale_points(SushiRuntime::span<const float> points,
                          SushiRuntime::span<const float> strides,
                          SushiRuntime::span<float> scaled) noexcept
        {
            const Status sizes = check_scale_sizes(points.size(), strides.size(), scaled.size());
            SA_FATAL_IF(!sizes.is_ok(), "{}", sizes.message());

            for (std::size_t value = 0; value < points.size(); ++value)
                scaled[value] = points[value] * strides[value / K_POINT_VALUES];
        }

    } // namespace Vision::Detect::Free
} // namespace SushiAI
