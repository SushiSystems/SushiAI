/**************************************************************************/
/* coarse_dropout_transform.cpp                                           */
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
 * @file coarse_dropout_transform.cpp
 * @brief Implements the draw and the fill of the holes.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/coarse_dropout_transform.hpp>

#include <algorithm>
#include <cstring>

#include <SushiAI/seam/seam.hpp>

namespace SushiAI::Vision::Imaging
{
    Result<std::unique_ptr<CoarseDropoutTransform>> CoarseDropoutTransform::make(
        const CoarseDropoutSettings& settings) noexcept
    {
        SA_FAIL_IF(settings.holes_max < 1 ||
                       !(settings.side_min > 0.0f && settings.side_min <= settings.side_max &&
                         settings.side_max <= 1.0f),
                   StatusCode::InvalidDescription,
                   "CoarseDropout: {} holes of sides [{}, {}]; holes are at least 1 and sides in "
                   "(0, 1]",
                   settings.holes_max, settings.side_min, settings.side_max);

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<CoarseDropoutTransform>(new CoarseDropoutTransform(settings));
        });
    }

    Status CoarseDropoutTransform::apply(Image& image, Random& random) noexcept
    {
        const std::uint32_t holes =
            1 + random.index(static_cast<std::uint32_t>(settings_.holes_max));
        const std::int32_t channels = image.channels();

        for (std::uint32_t hole = 0; hole < holes; ++hole)
        {
            const std::int32_t height = std::max(
                1, static_cast<std::int32_t>(
                       random.uniform(settings_.side_min, settings_.side_max) * image.height()));
            const std::int32_t width = std::max(
                1, static_cast<std::int32_t>(
                       random.uniform(settings_.side_min, settings_.side_max) * image.width()));
            const auto top = static_cast<std::int32_t>(
                random.index(static_cast<std::uint32_t>(image.height() - height + 1)));
            const auto left = static_cast<std::int32_t>(
                random.index(static_cast<std::uint32_t>(image.width() - width + 1)));

            for (std::int32_t y = top; y < top + height; ++y)
                std::memset(image.row(y) + left * channels, settings_.value,
                            static_cast<std::size_t>(width * channels));
        }

        return Status();
    }
} // namespace SushiAI::Vision::Imaging
