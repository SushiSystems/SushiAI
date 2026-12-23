/**************************************************************************/
/* resample.cpp                                                           */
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
 * @file resample.cpp
 * @brief Implements the bicubic and area resize kernels.
 * @author Mustafa Garip
 */

#include "resample.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace SushiAI::Vision::Imaging::Detail
{
    namespace
    {
        /** @brief Holds the source positions and weights one output coordinate reads. */
        struct Taps
        {
            std::int32_t first = 0;           /**< First source position, possibly below 0. */
            std::array<float, 4> weights{};   /**< One weight per position from first. */
        };

        /** @brief Returns the Keys cubic kernel with a = -0.5 at distance x. */
        [[nodiscard]] float cubic(float x) noexcept
        {
            const float d = std::fabs(x);
            if (d < 1.0f)
                return (1.5f * d - 2.5f) * d * d + 1.0f;
            if (d < 2.0f)
                return ((-0.5f * d + 2.5f) * d - 4.0f) * d + 2.0f;
            return 0.0f;
        }

        /** @brief Returns the four taps of each output coordinate along one axis. */
        [[nodiscard]] std::vector<Taps> cubic_taps(std::int32_t source, std::int32_t output)
        {
            const float step = static_cast<float>(source) / static_cast<float>(output);
            std::vector<Taps> taps(static_cast<std::size_t>(output));

            for (std::int32_t i = 0; i < output; ++i)
            {
                const float position = (static_cast<float>(i) + 0.5f) * step - 0.5f;
                const auto lower = static_cast<std::int32_t>(std::floor(position));
                Taps& entry = taps[static_cast<std::size_t>(i)];
                entry.first = lower - 1;
                for (std::int32_t k = 0; k < 4; ++k)
                    entry.weights[static_cast<std::size_t>(k)] =
                        cubic(position - static_cast<float>(entry.first + k));
            }

            return taps;
        }

        /** @brief Returns a sample value rounded to a byte. */
        [[nodiscard]] std::uint8_t to_byte(float value) noexcept
        {
            return static_cast<std::uint8_t>(std::min(255.0f, std::max(0.0f, value + 0.5f)));
        }
    } // namespace

    void resize_bicubic(ImageView source, ImageSize size, Image& destination)
    {
        const std::int32_t channels = source.channels();
        destination.reset(size, channels);

        const std::vector<Taps> columns = cubic_taps(source.width(), size.width);
        const std::vector<Taps> rows = cubic_taps(source.height(), size.height);

        for (std::int32_t y = 0; y < size.height; ++y)
        {
            const Taps& row = rows[static_cast<std::size_t>(y)];
            std::uint8_t* out = destination.row(y);

            for (std::int32_t x = 0; x < size.width; ++x)
            {
                const Taps& column = columns[static_cast<std::size_t>(x)];

                for (std::int32_t channel = 0; channel < channels; ++channel)
                {
                    float sum = 0.0f;
                    for (std::int32_t j = 0; j < 4; ++j)
                    {
                        const std::int32_t sy =
                            std::clamp(row.first + j, 0, source.height() - 1);
                        const std::uint8_t* line = source.row(sy);

                        float across = 0.0f;
                        for (std::int32_t k = 0; k < 4; ++k)
                        {
                            const std::int32_t sx =
                                std::clamp(column.first + k, 0, source.width() - 1);
                            across += column.weights[static_cast<std::size_t>(k)] *
                                      static_cast<float>(line[sx * channels + channel]);
                        }
                        sum += row.weights[static_cast<std::size_t>(j)] * across;
                    }
                    *out++ = to_byte(sum);
                }
            }
        }
    }

    void resize_area(ImageView source, ImageSize size, Image& destination)
    {
        const std::int32_t channels = source.channels();
        destination.reset(size, channels);

        const double step_x = static_cast<double>(source.width()) / size.width;
        const double step_y = static_cast<double>(source.height()) / size.height;

        for (std::int32_t y = 0; y < size.height; ++y)
        {
            const double top = y * step_y;
            const double bottom = std::min<double>((y + 1) * step_y, source.height());
            std::uint8_t* out = destination.row(y);

            for (std::int32_t x = 0; x < size.width; ++x)
            {
                const double left = x * step_x;
                const double right = std::min<double>((x + 1) * step_x, source.width());

                for (std::int32_t channel = 0; channel < channels; ++channel)
                {
                    double sum = 0.0;
                    double area = 0.0;
                    for (auto sy = static_cast<std::int32_t>(top); sy < bottom; ++sy)
                    {
                        const double cover_y = std::min<double>(sy + 1, bottom) -
                                               std::max<double>(sy, top);
                        const std::uint8_t* line = source.row(sy);
                        for (auto sx = static_cast<std::int32_t>(left); sx < right; ++sx)
                        {
                            const double cover = cover_y * (std::min<double>(sx + 1, right) -
                                                            std::max<double>(sx, left));
                            sum += cover * line[sx * channels + channel];
                            area += cover;
                        }
                    }
                    *out++ = to_byte(static_cast<float>(area > 0.0 ? sum / area : 0.0));
                }
            }
        }
    }
} // namespace SushiAI::Vision::Imaging::Detail
