/**************************************************************************/
/* random_resized_crop_transform.cpp                                      */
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
 * @file random_resized_crop_transform.cpp
 * @brief Implements the draw of a crop, its resize and the labels that follow it.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/random_resized_crop_transform.hpp>

#include <algorithm>
#include <cmath>
#include <utility>

#include <SushiAI/seam/seam.hpp>
#include <SushiAI/vision/imaging/resize.hpp>

#include "crop.hpp"
#include "label_mapping.hpp"
#include "resample.hpp"

namespace SushiAI::Vision::Imaging
{
    namespace
    {
        /** @brief Holds how many area and ratio draws are tried before the central crop. */
        constexpr std::int32_t K_ATTEMPTS = 10;

        /** @brief Draws the rectangle of the crop inside an image. */
        [[nodiscard]] Detail::PixelRect draw_rect(const RandomResizedCropSettings& settings,
                                                  ImageSize source, Random& random) noexcept
        {
            const auto area = static_cast<float>(source.height) * static_cast<float>(source.width);
            const float low = std::log(settings.ratio_min);
            const float high = std::log(settings.ratio_max);

            for (std::int32_t attempt = 0; attempt < K_ATTEMPTS; ++attempt)
            {
                const float target = area * random.uniform(settings.scale_min, settings.scale_max);
                const float ratio = std::exp(random.uniform(low, high));
                const auto width =
                    static_cast<std::int32_t>(std::lround(std::sqrt(target * ratio)));
                const auto height =
                    static_cast<std::int32_t>(std::lround(std::sqrt(target / ratio)));

                if (width < 1 || height < 1 || width > source.width || height > source.height)
                    continue;

                const auto left = static_cast<std::int32_t>(
                    random.index(static_cast<std::uint32_t>(source.width - width + 1)));
                const auto top = static_cast<std::int32_t>(
                    random.index(static_cast<std::uint32_t>(source.height - height + 1)));
                return Detail::PixelRect{left, top, width, height};
            }

            const float shape = static_cast<float>(source.width) /
                                static_cast<float>(source.height);
            std::int32_t width = source.width;
            std::int32_t height = source.height;
            if (shape < settings.ratio_min)
                height = std::max(1, static_cast<std::int32_t>(
                                         std::lround(source.width / settings.ratio_min)));
            else if (shape > settings.ratio_max)
                width = std::max(1, static_cast<std::int32_t>(
                                        std::lround(source.height * settings.ratio_max)));

            width = std::min(width, source.width);
            height = std::min(height, source.height);
            return Detail::PixelRect{(source.width - width) / 2, (source.height - height) / 2,
                                     width, height};
        }
    } // namespace

    Result<std::unique_ptr<RandomResizedCropTransform>> RandomResizedCropTransform::make(
        const RandomResizedCropSettings& settings, ImageSize output) noexcept
    {
        SA_FAIL_IF(!(settings.scale_min > 0.0f && settings.scale_min <= settings.scale_max &&
                     settings.scale_max <= 1.0f),
                   StatusCode::InvalidDescription,
                   "RandomResizedCrop: an area range of [{}, {}] is not inside (0, 1]",
                   settings.scale_min, settings.scale_max);
        SA_FAIL_IF(!(settings.ratio_min > 0.0f && settings.ratio_min <= settings.ratio_max),
                   StatusCode::InvalidDescription,
                   "RandomResizedCrop: a ratio range of [{}, {}] is empty or not above 0",
                   settings.ratio_min, settings.ratio_max);
        SA_FAIL_IF(!is_valid_size(output), StatusCode::InvalidDescription,
                   "RandomResizedCrop: an output size of {}x{} is outside [1, {}]", output.height,
                   output.width, K_MAX_IMAGE_SIDE);

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<RandomResizedCropTransform>(
                new RandomResizedCropTransform(settings, output));
        });
    }

    Status RandomResizedCropTransform::apply(SampleCanvas& canvas, Random& random) noexcept
    {
        const Detail::PixelRect rect = draw_rect(settings_, canvas.image.size(), random);
        Interpolation kernel = settings_.interpolation;
        if (kernel == Interpolation::Random)
            kernel = static_cast<Interpolation>(random.index(3));

        return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]() -> Status
        {
            Detail::crop_pixels(canvas.image.view(), rect, crop_);
            if (kernel == Interpolation::Bicubic)
                Detail::resize_bicubic(crop_.view(), output_, image_);
            else if (kernel == Interpolation::Area)
                Detail::resize_area(crop_.view(), output_, image_);
            else
                SA_TRY(resize_bilinear(crop_.view(), output_, image_));
            std::swap(canvas.image, image_);

            if (canvas.mask != nullptr)
            {
                Detail::crop_pixels(canvas.mask->view(), rect, mask_crop_);
                resize_nearest(mask_crop_.view(), output_, mask_);
                std::swap(*canvas.mask, mask_);
            }

            const float scale_x = static_cast<float>(output_.width) / rect.width;
            const float scale_y = static_cast<float>(output_.height) / rect.height;
            const auto left = static_cast<float>(rect.left);
            const auto top = static_cast<float>(rect.top);
            Detail::MappedFilter filter;
            filter.scale_x = scale_x;
            filter.scale_y = scale_y;
            canvas.labels = Detail::map_labels(
                canvas.labels,
                [=](const Point& point)
                {
                    return Point{(point.x - left) * scale_x, (point.y - top) * scale_y};
                },
                output_, filter);
            return Status();
        });
    }
    Status RandomResizedCropTransform::check_content(const SampleContent&) const noexcept
    {
        return Status();
    }
} // namespace SushiAI::Vision::Imaging
