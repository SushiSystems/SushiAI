/**************************************************************************/
/* crop.cpp                                                               */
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
 * @file crop.cpp
 * @brief Implements the crop of a sample's pixels, mask and labels.
 * @author Mustafa Garip
 */

#include "crop.hpp"

#include <cstring>
#include <utility>

#include "label_mapping.hpp"

namespace SushiAI::Vision::Imaging::Detail
{
    void crop_pixels(ImageView source, const PixelRect& rect, Image& destination) noexcept
    {
        destination.reset(ImageSize{rect.height, rect.width}, source.channels());

        const auto channels = static_cast<std::size_t>(source.channels());
        const std::size_t bytes = static_cast<std::size_t>(rect.width) * channels;

        for (std::int32_t y = 0; y < rect.height; ++y)
        {
            std::memcpy(destination.row(y),
                        source.row(rect.top + y) + static_cast<std::size_t>(rect.left) * channels,
                        bytes);
        }
    }

    void crop_canvas(SampleCanvas& canvas, const PixelRect& rect, Image& image_scratch,
                     Image& mask_scratch)
    {
        const auto left = static_cast<float>(rect.left);
        const auto top = static_cast<float>(rect.top);

        crop_pixels(canvas.image.view(), rect, image_scratch);
        std::swap(canvas.image, image_scratch);

        if (canvas.mask != nullptr)
        {
            crop_pixels(canvas.mask->view(), rect, mask_scratch);
            std::swap(*canvas.mask, mask_scratch);
        }

        canvas.labels = map_labels(
            canvas.labels,
            [left, top](const Point& point) { return Point{point.x - left, point.y - top}; },
            canvas.image.size(), MappedFilter{});
    }
} // namespace SushiAI::Vision::Imaging::Detail
