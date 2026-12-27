/**************************************************************************/
/* anchor_leaves.cpp                                                      */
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
 * @file anchor_leaves.cpp
 * @brief Implements the anchor points and strides repeated for every image of a batch.
 * @author Mustafa Garip
 * @see modules/vision/detect/include/SushiAI/vision/detect/free/anchor_leaves.md
 */

#include <SushiAI/vision/detect/free/anchor_leaves.hpp>

#include <algorithm>
#include <cstddef>

#include <SushiAI/failure/check.hpp>
#include <SushiAI/vision/detect/box_format.hpp>

namespace SushiAI
{
    namespace Vision::Detect::Free
    {
        namespace
        {
            /** @brief Copies the first @p count values of @p values over the rest of it. */
            void repeat_first(std::vector<float>& values, std::size_t count)
            {
                for (std::size_t at = count; at < values.size(); at += count)
                    std::copy_n(values.data(), count, values.data() + at);
            }
        } // namespace

        Status build_anchor_leaves(SushiRuntime::span<const FeatureLevel> levels,
                                   std::int64_t batch, AnchorLeaves& leaves) noexcept
        {
            SA_FAIL_IF(batch < 1 || levels.empty(), StatusCode::InvalidDescription,
                       "anchor leaves take a positive batch and at least one level; got batch {} "
                       "and {} levels",
                       batch, levels.size());
            SA_TRY_ASSIGN(const std::int64_t count, count_anchors(levels));

            const std::size_t images = static_cast<std::size_t>(batch);
            const std::size_t anchors = static_cast<std::size_t>(count);
            const std::size_t point_values = anchors * K_POINT_VALUES;
            const std::size_t stride_values = anchors * K_BOX_VALUES;
            std::vector<float> strides(anchors);
            leaves.points.resize(images * point_values);
            leaves.strides.resize(images * stride_values);

            SA_TRY(make_anchors(levels, {leaves.points.data(), point_values}, strides));
            for (std::size_t value = 0; value < stride_values; ++value)
                leaves.strides[value] = strides[value / K_BOX_VALUES];

            repeat_first(leaves.points, point_values);
            repeat_first(leaves.strides, stride_values);
            return Status();
        }

    } // namespace Vision::Detect::Free
} // namespace SushiAI
