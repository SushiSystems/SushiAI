/**************************************************************************/
/* warp.hpp                                                               */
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
 * @file warp.hpp
 * @brief Declares inverse warps over a coordinate map and the 3x3 matrices they use.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/imaging/polygon.hpp>

namespace SushiAI::Vision::Imaging::Detail
{
    /** @brief Holds a row-major 3x3 matrix of a projective map of the plane. */
    using Matrix3 = std::array<float, 9>;

    /** @brief Returns the identity matrix. */
    [[nodiscard]] inline Matrix3 identity3() noexcept
    {
        return Matrix3{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    }

    /** @brief Returns a * b, each term summed left to right. */
    [[nodiscard]] Matrix3 multiply3(const Matrix3& a, const Matrix3& b) noexcept;

    /** @brief Writes the inverse of @p m; false when it has none. */
    [[nodiscard]] bool invert3(const Matrix3& m, Matrix3& inverse) noexcept;

    /** @brief Returns the point a projective matrix maps @p point to. */
    [[nodiscard]] inline Point project(const Matrix3& m, const Point& point) noexcept
    {
        const float w = m[6] * point.x + m[7] * point.y + m[8];
        return Point{(m[0] * point.x + m[1] * point.y + m[2]) / w,
                     (m[3] * point.x + m[4] * point.y + m[5]) / w};
    }

    /** @brief Reads one channel at (x, y), or @p border outside the image. */
    [[nodiscard]] inline float sample_or(ImageView source, std::int32_t x, std::int32_t y,
                                         std::int32_t channel, std::uint8_t border) noexcept
    {
        if (x < 0 || y < 0 || x >= source.width() || y >= source.height())
            return static_cast<float>(border);

        return static_cast<float>(source.row(y)[x * source.channels() + channel]);
    }

    /**
     * @brief Fills an image of @p size with bilinear samples at source_of(x, y).
     * @tparam Source Callable as Point(float x, float y) on output pixel indices.
     * @param destination Reset to @p size; not the source.
     */
    template <typename Source>
    void warp_bilinear(ImageView source, ImageSize size, std::uint8_t border, Source&& source_of,
                       Image& destination)
    {
        const std::int32_t channels = source.channels();
        destination.reset(size, channels);

        for (std::int32_t y = 0; y < size.height; ++y)
        {
            std::uint8_t* out = destination.row(y);

            for (std::int32_t x = 0; x < size.width; ++x)
            {
                const Point from = source_of(static_cast<float>(x), static_cast<float>(y));
                const float left = std::floor(from.x);
                const float top = std::floor(from.y);

                if (!(left >= -1.0f && left < static_cast<float>(source.width()) &&
                      top >= -1.0f && top < static_cast<float>(source.height())))
                {
                    for (std::int32_t c = 0; c < channels; ++c)
                        *out++ = border;
                    continue;
                }

                const auto x0 = static_cast<std::int32_t>(left);
                const auto y0 = static_cast<std::int32_t>(top);
                const float fx = from.x - left;
                const float fy = from.y - top;

                for (std::int32_t c = 0; c < channels; ++c)
                {
                    const float upper = (1.0f - fx) * sample_or(source, x0, y0, c, border) +
                                        fx * sample_or(source, x0 + 1, y0, c, border);
                    const float lower = (1.0f - fx) * sample_or(source, x0, y0 + 1, c, border) +
                                        fx * sample_or(source, x0 + 1, y0 + 1, c, border);
                    *out++ = static_cast<std::uint8_t>((1.0f - fy) * upper + fy * lower + 0.5f);
                }
            }
        }
    }

    /**
     * @brief Fills an image of @p size with the nearest sample at source_of(x, y).
     * @tparam Source Callable as Point(float x, float y) on output pixel indices.
     * @param destination Reset to @p size; not the source.
     */
    template <typename Source>
    void warp_nearest(ImageView source, ImageSize size, std::uint8_t border, Source&& source_of,
                      Image& destination)
    {
        const std::int32_t channels = source.channels();
        destination.reset(size, channels);

        for (std::int32_t y = 0; y < size.height; ++y)
        {
            std::uint8_t* out = destination.row(y);

            for (std::int32_t x = 0; x < size.width; ++x)
            {
                const Point from = source_of(static_cast<float>(x), static_cast<float>(y));
                const float column = std::floor(from.x + 0.5f);
                const float row = std::floor(from.y + 0.5f);
                const bool is_inside = column >= 0.0f &&
                                       column < static_cast<float>(source.width()) &&
                                       row >= 0.0f && row < static_cast<float>(source.height());

                for (std::int32_t c = 0; c < channels; ++c)
                {
                    *out++ = is_inside ? source.row(static_cast<std::int32_t>(row))
                                             [static_cast<std::int32_t>(column) * channels + c]
                                       : border;
                }
            }
        }
    }
} // namespace SushiAI::Vision::Imaging::Detail
