/**************************************************************************/
/* grid_mask_transform.cpp                                                */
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
 * @file grid_mask_transform.cpp
 * @brief Implements the lattice of occluding squares.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/grid_mask_transform.hpp>

#include <algorithm>
#include <cmath>

#include <SushiAI/seam/seam.hpp>

namespace SushiAI::Vision::Imaging
{
    Result<std::unique_ptr<GridMaskTransform>> GridMaskTransform::make(
        const GridMaskSettings& settings) noexcept
    {
        SA_FAIL_IF(!(settings.period_min > 0.0f && settings.period_min <= settings.period_max &&
                     settings.period_max <= 1.0f) ||
                       !(settings.ratio > 0.0f && settings.ratio < 1.0f),
                   StatusCode::InvalidDescription,
                   "GridMask: periods [{}, {}] in (0, 1] and a ratio of {} in (0, 1)",
                   settings.period_min, settings.period_max, settings.ratio);

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<GridMaskTransform>(new GridMaskTransform(settings));
        });
    }

    Status GridMaskTransform::apply(Image& image, Random& random) noexcept
    {
        const auto side = static_cast<float>(std::min(image.height(), image.width()));
        const std::int32_t period = std::max(
            2, static_cast<std::int32_t>(
                   std::lround(random.uniform(settings_.period_min, settings_.period_max) * side)));
        const std::int32_t hole = std::max(
            1, static_cast<std::int32_t>(std::lround(settings_.ratio * period)));
        const auto shift_x =
            static_cast<std::int32_t>(random.index(static_cast<std::uint32_t>(period)));
        const auto shift_y =
            static_cast<std::int32_t>(random.index(static_cast<std::uint32_t>(period)));
        const std::int32_t channels = image.channels();

        for (std::int32_t y = 0; y < image.height(); ++y)
        {
            if ((y + shift_y) % period >= hole)
                continue;

            std::uint8_t* out = image.row(y);
            for (std::int32_t x = 0; x < image.width(); ++x)
            {
                if ((x + shift_x) % period < hole)
                    std::fill_n(out + x * channels, channels, settings_.value);
            }
        }

        return Status();
    }
} // namespace SushiAI::Vision::Imaging
