/**************************************************************************/
/* random_erasing_transform.cpp                                           */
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
 * @file random_erasing_transform.cpp
 * @brief Implements the draw of an erased rectangle and its fill.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/random_erasing_transform.hpp>

#include <array>
#include <cmath>

#include <SushiAI/seam/seam.hpp>

#include "channel_means.hpp"

namespace SushiAI::Vision::Imaging
{
    namespace
    {
        /** @brief Holds how many rectangles are drawn before the image stays whole. */
        constexpr std::int32_t K_ATTEMPTS = 10;
    } // namespace

    Result<std::unique_ptr<RandomErasingTransform>> RandomErasingTransform::make(
        const RandomErasingSettings& settings) noexcept
    {
        SA_FAIL_IF(!(settings.area_min > 0.0f && settings.area_min <= settings.area_max &&
                     settings.area_max < 1.0f) ||
                       !(settings.ratio_min > 0.0f && settings.ratio_min <= settings.ratio_max),
                   StatusCode::InvalidDescription,
                   "RandomErasing: an area range of [{}, {}] must lie in (0, 1) and a ratio "
                   "range of [{}, {}] above 0",
                   settings.area_min, settings.area_max, settings.ratio_min, settings.ratio_max);

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<RandomErasingTransform>(new RandomErasingTransform(settings));
        });
    }

    Status RandomErasingTransform::apply(Image& image, Random& random) noexcept
    {
        const auto area = static_cast<float>(image.height()) * static_cast<float>(image.width());
        const float low = std::log(settings_.ratio_min);
        const float high = std::log(settings_.ratio_max);

        for (std::int32_t attempt = 0; attempt < K_ATTEMPTS; ++attempt)
        {
            const float target = area * random.uniform(settings_.area_min, settings_.area_max);
            const float ratio = std::exp(random.uniform(low, high));
            const auto height = static_cast<std::int32_t>(std::lround(std::sqrt(target * ratio)));
            const auto width = static_cast<std::int32_t>(std::lround(std::sqrt(target / ratio)));
            if (height < 1 || width < 1 || height >= image.height() || width >= image.width())
                continue;

            const auto top = static_cast<std::int32_t>(
                random.index(static_cast<std::uint32_t>(image.height() - height + 1)));
            const auto left = static_cast<std::int32_t>(
                random.index(static_cast<std::uint32_t>(image.width() - width + 1)));
            const std::array<std::uint8_t, K_MAX_CHANNELS> means =
                Detail::channel_means(image.view());
            const std::int32_t channels = image.channels();

            for (std::int32_t y = top; y < top + height; ++y)
            {
                std::uint8_t* out = image.row(y) + left * channels;
                for (std::int32_t x = 0; x < width * channels; ++x)
                {
                    if (settings_.fill == EraseFill::Noise)
                        out[x] = static_cast<std::uint8_t>(random.index(256));
                    else if (settings_.fill == EraseFill::Mean)
                        out[x] = means[static_cast<std::size_t>(x % channels)];
                    else
                        out[x] = settings_.value;
                }
            }

            return Status();
        }

        return Status();
    }
} // namespace SushiAI::Vision::Imaging
