/**************************************************************************/
/* object_centric_crop_transform.cpp                                      */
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
 * @file object_centric_crop_transform.cpp
 * @brief Implements the choice of an object and the window around it.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/object_centric_crop_transform.hpp>

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <vector>

#include <SushiAI/seam/seam.hpp>

#include "crop.hpp"

namespace SushiAI::Vision::Imaging
{
    namespace
    {
        /** @brief Draws the index of an object, rarer classes first when asked to. */
        [[nodiscard]] std::size_t draw_object(const Labels& labels, bool favour_rare,
                                              Random& random)
        {
            const std::size_t count = labels.size();
            if (!favour_rare)
                return random.index(static_cast<std::uint32_t>(count));

            std::unordered_map<std::int32_t, float> per_class;
            for (std::int32_t class_id : labels.classes())
                per_class[class_id] += 1.0f;

            const float total = static_cast<float>(per_class.size());
            float point = random.uniform() * total;
            for (std::size_t i = 0; i < count; ++i)
            {
                point -= 1.0f / per_class[labels.classes()[i]];
                if (point < 0.0f)
                    return i;
            }

            return count - 1;
        }
    } // namespace

    Result<std::unique_ptr<ObjectCentricCropTransform>> ObjectCentricCropTransform::make(
        const ObjectCentricCropSettings& settings) noexcept
    {
        SA_FAIL_IF(!(settings.scale_min > 0.0f && settings.scale_min <= settings.scale_max &&
                     settings.scale_max <= 1.0f) ||
                       !(settings.jitter >= 0.0f && settings.jitter <= 0.5f),
                   StatusCode::InvalidDescription,
                   "ObjectCentricCrop: a scale range of [{}, {}] must lie in (0, 1] and a jitter "
                   "of {} in [0, 0.5]",
                   settings.scale_min, settings.scale_max, settings.jitter);

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<ObjectCentricCropTransform>(
                new ObjectCentricCropTransform(settings));
        });
    }

    Status ObjectCentricCropTransform::apply(SampleCanvas& canvas, Random& random) noexcept
    {
        const ImageSize size = canvas.image.size();
        const float scale = random.uniform(settings_.scale_min, settings_.scale_max);
        const auto width = std::clamp(
            static_cast<std::int32_t>(std::lround(scale * size.width)), 1, size.width);
        const auto height = std::clamp(
            static_cast<std::int32_t>(std::lround(scale * size.height)), 1, size.height);

        return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            float x = random.uniform(0.0f, static_cast<float>(size.width));
            float y = random.uniform(0.0f, static_cast<float>(size.height));
            if (!canvas.labels.is_empty())
            {
                const PixelBox& box = canvas.labels.boxes()[draw_object(
                    canvas.labels, settings_.favour_rare, random)];
                x = 0.5f * (box.x1 + box.x2);
                y = 0.5f * (box.y1 + box.y2);
            }
            x += random.uniform(-settings_.jitter, settings_.jitter) * width;
            y += random.uniform(-settings_.jitter, settings_.jitter) * height;

            const auto left = std::clamp(
                static_cast<std::int32_t>(std::lround(x - 0.5f * width)), 0, size.width - width);
            const auto top = std::clamp(
                static_cast<std::int32_t>(std::lround(y - 0.5f * height)), 0,
                size.height - height);
            Detail::crop_canvas(canvas, Detail::PixelRect{left, top, width, height}, image_,
                                mask_);
            return Status();
        });
    }
    Status ObjectCentricCropTransform::check_content(const SampleContent&) const noexcept
    {
        return Status();
    }
} // namespace SushiAI::Vision::Imaging
