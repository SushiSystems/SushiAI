/**************************************************************************/
/* motion_blur_transform.cpp                                              */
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
 * @file motion_blur_transform.cpp
 * @brief Implements the line kernel of the motion blur.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/motion_blur_transform.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

#include <SushiAI/seam/seam.hpp>

namespace SushiAI::Vision::Imaging
{
    namespace
    {
        /** @brief Holds the longest line a kernel may have. */
        constexpr std::int32_t K_LENGTH_LIMIT = 63;

        /** @brief Holds pi as a float. */
        constexpr float K_PI = 3.14159265358979323846f;
    } // namespace

    Result<std::unique_ptr<MotionBlurTransform>> MotionBlurTransform::make(
        const MotionBlurSettings& settings) noexcept
    {
        SA_FAIL_IF(settings.length_max < 3 || settings.length_max > K_LENGTH_LIMIT ||
                       settings.length_max % 2 == 0,
                   StatusCode::InvalidDescription,
                   "MotionBlur: a length of {} is not odd and in [3, {}]", settings.length_max,
                   K_LENGTH_LIMIT);

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<MotionBlurTransform>(new MotionBlurTransform(settings));
        });
    }

    Status MotionBlurTransform::apply(Image& image, Random& random) noexcept
    {
        const std::int32_t radius =
            1 + static_cast<std::int32_t>(random.index(
                    static_cast<std::uint32_t>(settings_.length_max / 2)));
        const float angle = random.uniform(0.0f, K_PI);
        const float step_x = std::cos(angle);
        const float step_y = std::sin(angle);

        std::array<std::pair<std::int32_t, std::int32_t>, K_LENGTH_LIMIT> offsets{};
        const std::int32_t taps = 2 * radius + 1;
        for (std::int32_t k = 0; k < taps; ++k)
        {
            const auto t = static_cast<float>(k - radius);
            offsets[static_cast<std::size_t>(k)] = {
                static_cast<std::int32_t>(std::lround(t * step_x)),
                static_cast<std::int32_t>(std::lround(t * step_y))};
        }

        return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            const std::int32_t channels = image.channels();
            image_.reset(image.size(), channels);

            for (std::int32_t y = 0; y < image.height(); ++y)
            {
                std::uint8_t* out = image_.row(y);
                for (std::int32_t x = 0; x < image.width(); ++x)
                {
                    for (std::int32_t c = 0; c < channels; ++c)
                    {
                        std::uint32_t sum = 0;
                        for (std::int32_t k = 0; k < taps; ++k)
                        {
                            const auto& [dx, dy] = offsets[static_cast<std::size_t>(k)];
                            const std::int32_t sx = std::clamp(x + dx, 0, image.width() - 1);
                            const std::int32_t sy = std::clamp(y + dy, 0, image.height() - 1);
                            sum += image.row(sy)[sx * channels + c];
                        }
                        *out++ = static_cast<std::uint8_t>((sum + taps / 2) / taps);
                    }
                }
            }

            std::swap(image, image_);
            return Status();
        });
    }
} // namespace SushiAI::Vision::Imaging
