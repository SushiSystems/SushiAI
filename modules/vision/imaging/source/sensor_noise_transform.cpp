/**************************************************************************/
/* sensor_noise_transform.cpp                                             */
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
 * @file sensor_noise_transform.cpp
 * @brief Implements the normal draws and the impulses of the sensor noise.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/sensor_noise_transform.hpp>

#include <cmath>
#include <cstddef>

#include <SushiAI/seam/seam.hpp>

#include "adjustments.hpp"

namespace SushiAI::Vision::Imaging
{
    namespace
    {
        /** @brief Holds 2 pi as a float. */
        constexpr float K_TWO_PI = 6.28318530717958647692f;

        /** @brief Draws one standard normal value by Box-Muller. */
        [[nodiscard]] float normal(Random& random) noexcept
        {
            const float radius = std::sqrt(-2.0f * std::log(1.0f - random.uniform()));
            return radius * std::cos(K_TWO_PI * random.uniform());
        }
    } // namespace

    Result<std::unique_ptr<SensorNoiseTransform>> SensorNoiseTransform::make(
        const SensorNoiseSettings& settings) noexcept
    {
        SA_FAIL_IF(!(settings.gaussian_max >= 0.0f && settings.gaussian_max <= 128.0f &&
                     settings.shot_max >= 0.0f && settings.shot_max <= 16.0f &&
                     settings.salt_pepper_max >= 0.0f && settings.salt_pepper_max <= 0.5f),
                   StatusCode::InvalidDescription,
                   "SensorNoise: a gaussian of {} is in [0, 128], a shot gain of {} in [0, 16] "
                   "and an impulse fraction of {} in [0, 0.5]",
                   settings.gaussian_max, settings.shot_max, settings.salt_pepper_max);

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<SensorNoiseTransform>(new SensorNoiseTransform(settings));
        });
    }

    Status SensorNoiseTransform::apply(Image& image, Random& random) noexcept
    {
        const float read = random.uniform(0.0f, settings_.gaussian_max);
        const float shot = random.uniform(0.0f, settings_.shot_max);
        const float impulses = random.uniform(0.0f, settings_.salt_pepper_max);
        const std::size_t count = image.byte_count();
        std::uint8_t* const data = image.data();

        if (read > 0.0f || shot > 0.0f)
        {
            for (std::size_t i = 0; i < count; ++i)
            {
                const auto value = static_cast<float>(data[i]);
                const float deviation = std::sqrt(read * read + shot * value);
                data[i] = Detail::clamp_byte(value + deviation * normal(random));
            }
        }

        if (impulses > 0.0f)
        {
            const auto channels = static_cast<std::size_t>(image.channels());
            for (std::size_t i = 0; i < count; i += channels)
            {
                if (!random.bernoulli(impulses))
                    continue;

                const std::uint8_t value = random.bernoulli(0.5f) ? 255 : 0;
                for (std::size_t c = 0; c < channels; ++c)
                    data[i + c] = value;
            }
        }

        return Status();
    }
} // namespace SushiAI::Vision::Imaging
