/**************************************************************************/
/* hsv.cpp                                                                */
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
 * @file hsv.cpp
 * @brief Implements the hue, saturation and value jitter and both hexcone conversions.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/hsv.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>

#include "rounding.hpp"

namespace SushiAI::Vision::Imaging
{
    namespace
    {
        /** @brief Holds the hue steps between two corners of the hexcone. */
        constexpr std::int32_t K_SECTOR_STEPS = K_HUE_STEPS / 6;

        /** @brief Holds the largest level of a byte. */
        constexpr std::int32_t K_FULL = 255;

        /** @brief Holds the saturation times the hue offset at which a level reaches zero. */
        constexpr std::int32_t K_FULL_FALL = K_FULL * K_SECTOR_STEPS;

        /** @brief Returns a quotient of whole numbers not below zero, rounded half upwards. */
        [[nodiscard]] constexpr std::int32_t divide_rounded(std::int32_t dividend,
                                                            std::int32_t divisor) noexcept
        {
            return (2 * dividend + divisor) / (2 * divisor);
        }

        /** @brief Returns InvalidDescription unless a gain is finite and not negative. */
        [[nodiscard]] Status check_gain(float gain, const char* name) noexcept
        {
            SA_FAIL_IF(!std::isfinite(gain) || gain < 0.0f, StatusCode::InvalidDescription,
                       "validate_hsv: a {} gain of {} must be finite and not negative", name, gain);

            return Status();
        }

        /** @brief Returns the whole hue steps of a gain, in (-K_HUE_STEPS, K_HUE_STEPS). */
        [[nodiscard]] std::int32_t hue_steps(float gain) noexcept
        {
            const double steps = Detail::round_half_up(K_HUE_STEPS * static_cast<double>(gain));
            return static_cast<std::int32_t>(std::fmod(steps, K_HUE_STEPS));
        }

        /** @brief Returns a level times 1 + @p gain, rounded and held in [0, 255]. */
        [[nodiscard]] std::uint8_t scale_level(std::size_t level, float gain) noexcept
        {
            const double scaled =
                Detail::round_half_up(static_cast<double>(level) * (1.0 + gain));
            return static_cast<std::uint8_t>(std::clamp(scaled, 0.0, 255.0));
        }

        /** @brief Returns the hue of a colour whose largest and smallest level differ. */
        [[nodiscard]] std::int32_t hue_of(std::int32_t red, std::int32_t green, std::int32_t blue,
                                          std::int32_t largest, std::int32_t range) noexcept
        {
            std::int32_t corner = 4 * K_SECTOR_STEPS;
            std::int32_t lead = red - green;

            if (largest == red)
            {
                corner = 0;
                lead = green - blue;
            }
            else if (largest == green)
            {
                corner = 2 * K_SECTOR_STEPS;
                lead = blue - red;
            }

            // A full turn more keeps the dividend above zero; the modulo takes it away again.
            const std::int32_t dividend = (corner + K_HUE_STEPS) * range + K_SECTOR_STEPS * lead;
            return divide_rounded(dividend, range) % K_HUE_STEPS;
        }
    } // namespace

    Status validate_hsv(const HSVSettings& settings) noexcept
    {
        SA_TRY(check_gain(settings.hue_gain, "hue"));
        SA_TRY(check_gain(settings.saturation_gain, "saturation"));
        return check_gain(settings.value_gain, "value");
    }

    Result<HSVPlan> plan_hsv(const HSVSettings& settings, Random& random) noexcept
    {
        SA_TRY(validate_hsv(settings));

        HSVPlan plan;
        plan.hue = random.uniform(-1.0f, 1.0f) * settings.hue_gain;
        plan.saturation = random.uniform(-1.0f, 1.0f) * settings.saturation_gain;
        plan.value = random.uniform(-1.0f, 1.0f) * settings.value_gain;
        return plan;
    }

    bool is_hsv_identity(const HSVPlan& plan) noexcept
    {
        return plan.hue == 0.0f && plan.saturation == 0.0f && plan.value == 0.0f;
    }

    HSVTables make_hsv_tables(const HSVPlan& plan) noexcept
    {
        const std::int32_t shift = hue_steps(plan.hue) + K_HUE_STEPS;

        HSVTables tables;
        for (std::size_t x = 0; x < tables.hue.size(); ++x)
        {
            tables.hue[x] =
                static_cast<std::uint8_t>((static_cast<std::int32_t>(x) + shift) % K_HUE_STEPS);
            tables.saturation[x] = scale_level(x, plan.saturation);
            tables.value[x] = scale_level(x, plan.value);
        }

        return tables;
    }

    HSVPixel to_hsv(RGBPixel pixel) noexcept
    {
        const std::int32_t red = pixel.red;
        const std::int32_t green = pixel.green;
        const std::int32_t blue = pixel.blue;
        const std::int32_t largest = std::max({red, green, blue});
        const std::int32_t range = largest - std::min({red, green, blue});

        HSVPixel hsv;
        hsv.value = static_cast<std::uint8_t>(largest);
        if (range == 0)
            return hsv;

        hsv.saturation = static_cast<std::uint8_t>(divide_rounded(K_FULL * range, largest));
        hsv.hue = static_cast<std::uint8_t>(hue_of(red, green, blue, largest, range));
        return hsv;
    }

    RGBPixel to_rgb(HSVPixel pixel) noexcept
    {
        const std::int32_t value = pixel.value;
        const std::int32_t saturation = pixel.saturation;
        const std::int32_t offset = pixel.hue % K_SECTOR_STEPS;

        const auto level_after = [value](std::int32_t fall)
        {
            return static_cast<std::uint8_t>(
                divide_rounded(value * (K_FULL_FALL - fall), K_FULL_FALL));
        };
        const std::uint8_t low = level_after(saturation * K_SECTOR_STEPS);
        const std::uint8_t falling = level_after(saturation * offset);
        const std::uint8_t rising = level_after(saturation * (K_SECTOR_STEPS - offset));

        switch (pixel.hue / K_SECTOR_STEPS)
        {
            case 0:
                return RGBPixel{pixel.value, rising, low};
            case 1:
                return RGBPixel{falling, pixel.value, low};
            case 2:
                return RGBPixel{low, pixel.value, rising};
            case 3:
                return RGBPixel{low, falling, pixel.value};
            case 4:
                return RGBPixel{rising, low, pixel.value};
            default:
                return RGBPixel{pixel.value, low, falling};
        }
    }

    void apply_hsv(ImageView source, const HSVPlan& plan, Image& destination) noexcept
    {
        check_source(source, destination, "apply_hsv");
        destination.reset(source.size(), source.channels());

        if (source.channels() != K_RGB_CHANNELS || is_hsv_identity(plan))
        {
            std::memcpy(destination.data(), source.data(), source.byte_count());
            return;
        }

        const HSVTables tables = make_hsv_tables(plan);
        const std::uint8_t* in = source.data();
        const std::uint8_t* const end = in + source.byte_count();
        std::uint8_t* out = destination.data();

        for (; in != end; in += K_RGB_CHANNELS, out += K_RGB_CHANNELS)
        {
            HSVPixel hsv = to_hsv(RGBPixel{in[0], in[1], in[2]});
            hsv.hue = tables.hue[hsv.hue];
            hsv.saturation = tables.saturation[hsv.saturation];
            hsv.value = tables.value[hsv.value];

            const RGBPixel rgb = to_rgb(hsv);
            out[0] = rgb.red;
            out[1] = rgb.green;
            out[2] = rgb.blue;
        }
    }
} // namespace SushiAI::Vision::Imaging
