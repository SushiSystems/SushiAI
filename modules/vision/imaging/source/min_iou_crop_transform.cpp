/**************************************************************************/
/* min_iou_crop_transform.cpp                                             */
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
 * @file min_iou_crop_transform.cpp
 * @brief Implements the draw and the test of a minimum-overlap crop.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/min_iou_crop_transform.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

#include <SushiAI/seam/seam.hpp>

#include "crop.hpp"

namespace SushiAI::Vision::Imaging
{
    namespace
    {
        /** @brief Holds the overlaps a crop is drawn to keep. */
        constexpr std::array<float, 6> K_THRESHOLDS = {0.0f, 0.1f, 0.3f, 0.5f, 0.7f, 0.9f};

        /** @brief Returns intersection over union of a box and a crop rectangle. */
        [[nodiscard]] float overlap(const PixelBox& box, const Detail::PixelRect& rect) noexcept
        {
            const float left = std::max(box.x1, static_cast<float>(rect.left));
            const float top = std::max(box.y1, static_cast<float>(rect.top));
            const float right = std::min(box.x2, static_cast<float>(rect.left + rect.width));
            const float bottom = std::min(box.y2, static_cast<float>(rect.top + rect.height));
            const float inner = std::max(0.0f, right - left) * std::max(0.0f, bottom - top);
            const float whole = box_area(box) +
                                static_cast<float>(rect.width) * rect.height - inner;
            return whole > 0.0f ? inner / whole : 0.0f;
        }

        /** @brief Tells whether a box's centre lies inside a rectangle. */
        [[nodiscard]] bool holds_center(const Detail::PixelRect& rect, const PixelBox& box) noexcept
        {
            const float x = 0.5f * (box.x1 + box.x2);
            const float y = 0.5f * (box.y1 + box.y2);
            return x >= rect.left && x <= rect.left + rect.width && y >= rect.top &&
                   y <= rect.top + rect.height;
        }

        /** @brief Tells whether a crop keeps an object and every kept one overlaps enough. */
        [[nodiscard]] bool fits(const Labels& labels, const Detail::PixelRect& rect,
                                float threshold) noexcept
        {
            bool is_any = false;
            for (const PixelBox& box : labels.boxes())
            {
                if (!holds_center(rect, box))
                    continue;
                if (overlap(box, rect) < threshold)
                    return false;
                is_any = true;
            }
            return is_any;
        }
    } // namespace

    Result<std::unique_ptr<MinIoUCropTransform>> MinIoUCropTransform::make(
        const MinIoUCropSettings& settings) noexcept
    {
        SA_FAIL_IF(!(settings.min_side > 0.0f && settings.min_side <= 1.0f) ||
                       !(settings.max_aspect >= 1.0f) || settings.attempts < 1,
                   StatusCode::InvalidDescription,
                   "MinIoUCrop: a side fraction of {}, an aspect of {} and {} attempts; the side "
                   "is in (0, 1], the aspect at least 1 and the attempts at least 1",
                   settings.min_side, settings.max_aspect, settings.attempts);

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<MinIoUCropTransform>(new MinIoUCropTransform(settings));
        });
    }

    Status MinIoUCropTransform::apply(SampleCanvas& canvas, Random& random) noexcept
    {
        const float threshold = K_THRESHOLDS[random.index(K_THRESHOLDS.size())];
        const ImageSize size = canvas.image.size();
        if (canvas.labels.is_empty())
            return Status();

        for (std::int32_t attempt = 0; attempt < settings_.attempts; ++attempt)
        {
            const auto width = std::max(1, static_cast<std::int32_t>(std::lround(
                                               random.uniform(settings_.min_side, 1.0f) *
                                               static_cast<float>(size.width))));
            const auto height = std::max(1, static_cast<std::int32_t>(std::lround(
                                                random.uniform(settings_.min_side, 1.0f) *
                                                static_cast<float>(size.height))));
            const float aspect = static_cast<float>(std::max(width, height)) /
                                 static_cast<float>(std::min(width, height));
            if (aspect > settings_.max_aspect || width > size.width || height > size.height)
                continue;

            const auto left = static_cast<std::int32_t>(
                random.index(static_cast<std::uint32_t>(size.width - width + 1)));
            const auto top = static_cast<std::int32_t>(
                random.index(static_cast<std::uint32_t>(size.height - height + 1)));
            const Detail::PixelRect rect{left, top, width, height};
            if (!fits(canvas.labels, rect, threshold))
                continue;

            return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]()
            {
                const PixelBox* const boxes = canvas.labels.boxes().data();
                canvas.labels.keep_if([&](std::size_t i) { return holds_center(rect, boxes[i]); });
                Detail::crop_canvas(canvas, rect, image_, mask_);
                return Status();
            });
        }

        return Status();
    }
    Status MinIoUCropTransform::check_content(const SampleContent&) const noexcept
    {
        return Status();
    }
} // namespace SushiAI::Vision::Imaging
