/**************************************************************************/
/* boxes.cpp                                                              */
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
 * @file boxes.cpp
 * @brief Implements the box conversions, the moves of a box and the label filter.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/boxes.hpp>

#include <algorithm>

namespace SushiAI::Vision::Imaging
{
    PixelBox to_pixel_box(const NormalizedBox& box, ImageSize size) noexcept
    {
        const auto width = static_cast<float>(size.width);
        const auto height = static_cast<float>(size.height);
        const float half_width = box.width / 2.0f;
        const float half_height = box.height / 2.0f;

        return PixelBox{(box.x_center - half_width) * width, (box.y_center - half_height) * height,
                        (box.x_center + half_width) * width, (box.y_center + half_height) * height};
    }

    NormalizedBox to_normalized_box(const PixelBox& box, ImageSize size) noexcept
    {
        const auto width = static_cast<float>(size.width);
        const auto height = static_cast<float>(size.height);

        return NormalizedBox{(box.x1 + box.x2) / 2.0f / width, (box.y1 + box.y2) / 2.0f / height,
                             (box.x2 - box.x1) / width, (box.y2 - box.y1) / height};
    }

    PixelBox scale_box(const PixelBox& box, float scale_x, float scale_y) noexcept
    {
        return PixelBox{box.x1 * scale_x, box.y1 * scale_y, box.x2 * scale_x, box.y2 * scale_y};
    }

    PixelBox translate_box(const PixelBox& box, float offset_x, float offset_y) noexcept
    {
        return PixelBox{box.x1 + offset_x, box.y1 + offset_y, box.x2 + offset_x, box.y2 + offset_y};
    }

    PixelBox clip_box(const PixelBox& box, ImageSize size) noexcept
    {
        const auto right = static_cast<float>(size.width);
        const auto bottom = static_cast<float>(size.height);

        return PixelBox{std::clamp(box.x1, 0.0f, right), std::clamp(box.y1, 0.0f, bottom),
                        std::clamp(box.x2, 0.0f, right), std::clamp(box.y2, 0.0f, bottom)};
    }

    float box_area(const PixelBox& box) noexcept
    {
        return (box.x2 - box.x1) * (box.y2 - box.y1);
    }

    bool is_box_candidate(const PixelBox& before, const PixelBox& after,
                          const CandidateFilter& filter) noexcept
    {
        const bool has_long_sides =
            after.x2 - after.x1 > filter.min_side && after.y2 - after.y1 > filter.min_side;
        const float area_before = box_area(before);

        return has_long_sides && area_before > 0.0f &&
               box_area(after) > filter.min_area_ratio * area_before;
    }
} // namespace SushiAI::Vision::Imaging
