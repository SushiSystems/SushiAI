/**************************************************************************/
/* color_jitter_transform.cpp                                             */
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
 * @file color_jitter_transform.cpp
 * @brief Implements the drawn order and factors of the colour jitter.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/color_jitter_transform.hpp>

#include <array>
#include <utility>

#include <SushiAI/seam/seam.hpp>

#include "adjustments.hpp"

namespace SushiAI::Vision::Imaging
{
    Result<std::unique_ptr<ColorJitterTransform>> ColorJitterTransform::make(
        const ColorJitterSettings& settings) noexcept
    {
        const bool is_in_range =
            settings.brightness >= 0.0f && settings.brightness <= 1.0f &&
            settings.contrast >= 0.0f && settings.contrast <= 1.0f &&
            settings.saturation >= 0.0f && settings.saturation <= 1.0f && settings.hue >= 0.0f &&
            settings.hue <= 0.5f;
        SA_FAIL_IF(!is_in_range, StatusCode::InvalidDescription,
                   "ColorJitter: brightness {}, contrast {} and saturation {} are in [0, 1] and "
                   "hue {} in [0, 0.5]",
                   settings.brightness, settings.contrast, settings.saturation, settings.hue);

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<ColorJitterTransform>(new ColorJitterTransform(settings));
        });
    }

    Status ColorJitterTransform::apply(Image& image, Random& random) noexcept
    {
        std::array<std::uint32_t, 4> order = {0, 1, 2, 3};
        for (std::uint32_t i = 3; i > 0; --i)
            std::swap(order[i], order[random.index(i + 1)]);

        const float brightness =
            random.uniform(1.0f - settings_.brightness, 1.0f + settings_.brightness);
        const float contrast = random.uniform(1.0f - settings_.contrast, 1.0f + settings_.contrast);
        const float saturation =
            random.uniform(1.0f - settings_.saturation, 1.0f + settings_.saturation);
        const float hue = random.uniform(-settings_.hue, settings_.hue);

        for (std::uint32_t step : order)
        {
            if (step == 0 && settings_.brightness > 0.0f)
                Detail::adjust_brightness(image, brightness);
            else if (step == 1 && settings_.contrast > 0.0f)
                Detail::adjust_contrast(image, contrast);
            else if (step == 2 && settings_.saturation > 0.0f)
                Detail::adjust_saturation(image, saturation);
            else if (step == 3 && settings_.hue > 0.0f)
                Detail::shift_hue(image, hue);
        }

        return Status();
    }
} // namespace SushiAI::Vision::Imaging
