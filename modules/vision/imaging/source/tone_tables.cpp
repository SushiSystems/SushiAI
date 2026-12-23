/**************************************************************************/
/* tone_tables.cpp                                                        */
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
 * @file tone_tables.cpp
 * @brief Implements the gamma, posterize, solarize, autocontrast and equalize tables.
 * @author Mustafa Garip
 */

#include "tone_tables.hpp"

#include <cmath>
#include <cstddef>

namespace SushiAI::Vision::Imaging::Detail
{
    namespace
    {
        /** @brief Holds the count of bytes of each value in one channel. */
        using Histogram = std::array<std::uint64_t, 256>;

        /** @brief Returns the histogram of one channel. */
        [[nodiscard]] Histogram histogram_of(ImageView image, std::int32_t channel) noexcept
        {
            Histogram counts{};
            const std::int32_t channels = image.channels();
            for (std::int32_t y = 0; y < image.height(); ++y)
            {
                const std::uint8_t* in = image.row(y) + channel;
                for (std::int32_t x = 0; x < image.width(); ++x, in += channels)
                    ++counts[*in];
            }
            return counts;
        }
    } // namespace

    ByteTable gamma_table(float gamma) noexcept
    {
        ByteTable table{};
        for (std::size_t v = 0; v < table.size(); ++v)
            table[v] = clamp_byte(255.0f * std::pow(static_cast<float>(v) / 255.0f, gamma));
        return table;
    }

    ByteTable posterize_table(std::int32_t bits) noexcept
    {
        const auto mask = static_cast<std::uint8_t>(0xFFu << (8 - bits));
        ByteTable table{};
        for (std::size_t v = 0; v < table.size(); ++v)
            table[v] = static_cast<std::uint8_t>(v & mask);
        return table;
    }

    ByteTable solarize_table(std::int32_t threshold) noexcept
    {
        ByteTable table{};
        for (std::size_t v = 0; v < table.size(); ++v)
            table[v] = static_cast<std::uint8_t>(
                static_cast<std::int32_t>(v) >= threshold ? 255 - v : v);
        return table;
    }

    void auto_contrast_tables(ImageView image,
                              std::array<ByteTable, K_MAX_CHANNELS>& tables) noexcept
    {
        for (std::int32_t c = 0; c < image.channels(); ++c)
        {
            const Histogram counts = histogram_of(image, c);
            std::int32_t low = 0;
            std::int32_t high = 255;
            while (low < 255 && counts[static_cast<std::size_t>(low)] == 0)
                ++low;
            while (high > 0 && counts[static_cast<std::size_t>(high)] == 0)
                --high;

            ByteTable& table = tables[static_cast<std::size_t>(c)];
            const float scale = high > low ? 255.0f / static_cast<float>(high - low) : 1.0f;
            const std::int32_t offset = high > low ? low : 0;
            for (std::size_t v = 0; v < table.size(); ++v)
                table[v] = clamp_byte(scale * static_cast<float>(static_cast<int>(v) - offset));
        }
    }

    void equalize_tables(ImageView image,
                         std::array<ByteTable, K_MAX_CHANNELS>& tables) noexcept
    {
        for (std::int32_t c = 0; c < image.channels(); ++c)
        {
            const Histogram counts = histogram_of(image, c);
            std::uint64_t total = 0;
            std::uint64_t last = 0;
            for (std::uint64_t count : counts)
            {
                total += count;
                if (count != 0)
                    last = count;
            }

            ByteTable& table = tables[static_cast<std::size_t>(c)];
            const std::uint64_t step = (total - last) / 255;
            std::uint64_t running = step / 2;
            for (std::size_t v = 0; v < table.size(); ++v)
            {
                const std::uint64_t mapped = step == 0 ? v : running / step;
                table[v] = static_cast<std::uint8_t>(mapped > 255 ? 255 : mapped);
                running += counts[v];
            }
        }
    }
} // namespace SushiAI::Vision::Imaging::Detail
