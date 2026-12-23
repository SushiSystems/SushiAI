/**************************************************************************/
/* adjustments.cpp                                                        */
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
 * @file adjustments.cpp
 * @brief Implements the brightness, contrast, saturation, hue, gray and sharpness kernels.
 * @author Mustafa Garip
 */

#include "adjustments.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

#include <SushiAI/vision/imaging/hsv.hpp>

namespace SushiAI::Vision::Imaging::Detail
{
    namespace
    {
        /** @brief Passes every byte of every channel through one table. */
        void apply_table(Image& image, const ByteTable& table) noexcept
        {
            std::uint8_t* const data = image.data();
            const std::size_t count = image.byte_count();
            for (std::size_t i = 0; i < count; ++i)
                data[i] = table[data[i]];
        }

        /** @brief Returns the table of value -> offset + factor (value - offset). */
        [[nodiscard]] ByteTable blend_table(float offset, float factor) noexcept
        {
            ByteTable table{};
            for (std::size_t v = 0; v < table.size(); ++v)
                table[v] = clamp_byte(offset + factor * (static_cast<float>(v) - offset));
            return table;
        }
    } // namespace

    std::uint8_t clamp_byte(float value) noexcept
    {
        return static_cast<std::uint8_t>(std::min(255.0f, std::max(0.0f, value + 0.5f)));
    }

    std::uint8_t luminance(const std::uint8_t* rgb) noexcept
    {
        return static_cast<std::uint8_t>((299u * rgb[0] + 587u * rgb[1] + 114u * rgb[2] + 500u) /
                                         1000u);
    }

    void apply_tables(Image& image, const std::array<ByteTable, K_MAX_CHANNELS>& tables) noexcept
    {
        const auto channels = static_cast<std::size_t>(image.channels());
        std::uint8_t* const data = image.data();
        const std::size_t count = image.byte_count();
        for (std::size_t i = 0; i < count; ++i)
            data[i] = tables[i % channels][data[i]];
    }

    void adjust_brightness(Image& image, float factor) noexcept
    {
        apply_table(image, blend_table(0.0f, factor));
    }

    void adjust_contrast(Image& image, float factor) noexcept
    {
        const std::size_t pixels = static_cast<std::size_t>(image.height()) * image.width();
        const std::int32_t channels = image.channels();
        std::uint64_t total = 0;
        const std::uint8_t* in = image.data();

        for (std::size_t i = 0; i < pixels; ++i, in += channels)
            total += channels == K_RGB_CHANNELS ? luminance(in) : in[0];

        const float mean = pixels == 0 ? 0.0f : static_cast<float>(total) / pixels;
        apply_table(image, blend_table(mean, factor));
    }

    void adjust_saturation(Image& image, float factor) noexcept
    {
        if (image.channels() != K_RGB_CHANNELS)
            return;

        std::uint8_t* pixel = image.data();
        const std::size_t pixels = static_cast<std::size_t>(image.height()) * image.width();
        for (std::size_t i = 0; i < pixels; ++i, pixel += K_RGB_CHANNELS)
        {
            const float gray = luminance(pixel);
            for (std::int32_t c = 0; c < K_RGB_CHANNELS; ++c)
                pixel[c] = clamp_byte(gray + factor * (static_cast<float>(pixel[c]) - gray));
        }
    }

    void shift_hue(Image& image, float turns) noexcept
    {
        if (image.channels() != K_RGB_CHANNELS)
            return;

        const auto shift = static_cast<std::int32_t>(std::lround(turns * K_HUE_STEPS));
        const std::int32_t offset = ((shift % K_HUE_STEPS) + K_HUE_STEPS) % K_HUE_STEPS;
        if (offset == 0)
            return;

        std::uint8_t* pixel = image.data();
        const std::size_t pixels = static_cast<std::size_t>(image.height()) * image.width();
        for (std::size_t i = 0; i < pixels; ++i, pixel += K_RGB_CHANNELS)
        {
            HSVPixel hsv = to_hsv(RGBPixel{pixel[0], pixel[1], pixel[2]});
            hsv.hue = static_cast<std::uint8_t>((hsv.hue + offset) % K_HUE_STEPS);
            const RGBPixel rgb = to_rgb(hsv);
            pixel[0] = rgb.red;
            pixel[1] = rgb.green;
            pixel[2] = rgb.blue;
        }
    }

    void to_gray_rgb(Image& image) noexcept
    {
        if (image.channels() != K_RGB_CHANNELS)
            return;

        std::uint8_t* pixel = image.data();
        const std::size_t pixels = static_cast<std::size_t>(image.height()) * image.width();
        for (std::size_t i = 0; i < pixels; ++i, pixel += K_RGB_CHANNELS)
        {
            const std::uint8_t gray = luminance(pixel);
            pixel[0] = gray;
            pixel[1] = gray;
            pixel[2] = gray;
        }
    }

    void sharpen(ImageView source, float factor, Image& destination)
    {
        const std::int32_t channels = source.channels();
        destination.reset(source.size(), channels);

        for (std::int32_t y = 0; y < source.height(); ++y)
        {
            const std::uint8_t* in = source.row(y);
            std::uint8_t* out = destination.row(y);
            const bool is_border_row = y == 0 || y == source.height() - 1;

            for (std::int32_t x = 0; x < source.width(); ++x)
            {
                const bool is_border = is_border_row || x == 0 || x == source.width() - 1;
                for (std::int32_t c = 0; c < channels; ++c)
                {
                    const std::int32_t at = x * channels + c;
                    if (is_border)
                    {
                        out[at] = in[at];
                        continue;
                    }

                    std::int32_t sum = 4 * in[at];
                    for (std::int32_t dy = -1; dy <= 1; ++dy)
                    {
                        const std::uint8_t* line = source.row(y + dy);
                        sum += line[at - channels] + line[at] + line[at + channels];
                    }
                    const float smooth = static_cast<float>(sum) / 13.0f;
                    out[at] = clamp_byte(smooth + factor * (static_cast<float>(in[at]) - smooth));
                }
            }
        }
    }
} // namespace SushiAI::Vision::Imaging::Detail
