/**************************************************************************/
/* clahe_transform.cpp                                                    */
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
 * @file clahe_transform.cpp
 * @brief Implements the tile histograms, their clip and the blend of their tables.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/clahe_transform.hpp>

#include <algorithm>
#include <array>
#include <cmath>

#include <SushiAI/seam/seam.hpp>
#include <SushiAI/vision/imaging/hsv.hpp>

#include "adjustments.hpp"

namespace SushiAI::Vision::Imaging
{
    namespace
    {
        /** @brief Writes the clipped, equalised table of one tile of a plane. */
        void tile_table(const std::vector<std::uint8_t>& plane, std::int32_t width,
                        std::int32_t left, std::int32_t top, std::int32_t right,
                        std::int32_t bottom, float clip, std::uint8_t* table) noexcept
        {
            std::array<std::uint32_t, 256> counts{};
            for (std::int32_t y = top; y < bottom; ++y)
            {
                for (std::int32_t x = left; x < right; ++x)
                    ++counts[plane[static_cast<std::size_t>(y * width + x)]];
            }

            const auto area = static_cast<std::uint32_t>((right - left) * (bottom - top));
            const auto limit = std::max(1u, static_cast<std::uint32_t>(clip * area / 256.0f));
            std::uint32_t excess = 0;
            for (std::uint32_t& count : counts)
            {
                if (count > limit)
                {
                    excess += count - limit;
                    count = limit;
                }
            }

            const std::uint32_t share = excess / 256;
            std::uint32_t rest = excess % 256;
            std::uint32_t running = 0;
            for (std::size_t v = 0; v < counts.size(); ++v)
            {
                running += counts[v] + share + (rest > 0 ? 1 : 0);
                rest -= rest > 0 ? 1 : 0;
                table[v] = Detail::clamp_byte(255.0f * running / std::max(1u, area));
            }
        }
    } // namespace

    Result<std::unique_ptr<ClaheTransform>> ClaheTransform::make(
        const ClaheSettings& settings) noexcept
    {
        SA_FAIL_IF(settings.tiles < 1 || settings.tiles > 64 || !(settings.clip_max >= 1.0f),
                   StatusCode::InvalidDescription,
                   "CLAHE: {} tiles per side are in [1, 64] and a clip limit of {} at least 1",
                   settings.tiles, settings.clip_max);

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<ClaheTransform>(new ClaheTransform(settings));
        });
    }

    Status ClaheTransform::apply(Image& image, Random& random) noexcept
    {
        SA_FAIL_IF(image.channels() != K_RGB_CHANNELS, StatusCode::Incompatible,
                   "CLAHE: the image has {} channels; it equalises an RGB image",
                   image.channels());
        const float clip = random.uniform(1.0f, settings_.clip_max);

        return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            const std::int32_t width = image.width();
            const std::int32_t height = image.height();
            const std::int32_t tiles_x = std::min(settings_.tiles, width);
            const std::int32_t tiles_y = std::min(settings_.tiles, height);
            const std::size_t pixels = static_cast<std::size_t>(width) * height;
            value_.resize(pixels);

            std::uint8_t* pixel = image.data();
            for (std::size_t i = 0; i < pixels; ++i)
                value_[i] = std::max({pixel[i * 3], pixel[i * 3 + 1], pixel[i * 3 + 2]});

            tables_.resize(static_cast<std::size_t>(tiles_x * tiles_y) * 256);
            for (std::int32_t ty = 0; ty < tiles_y; ++ty)
            {
                for (std::int32_t tx = 0; tx < tiles_x; ++tx)
                {
                    tile_table(value_, width, tx * width / tiles_x, ty * height / tiles_y,
                               (tx + 1) * width / tiles_x, (ty + 1) * height / tiles_y, clip,
                               &tables_[static_cast<std::size_t>(ty * tiles_x + tx) * 256]);
                }
            }

            const auto table_of = [&](std::int32_t tx, std::int32_t ty, std::uint8_t v)
            {
                return static_cast<float>(
                    tables_[static_cast<std::size_t>(ty * tiles_x + tx) * 256 + v]);
            };

            for (std::int32_t y = 0; y < height; ++y)
            {
                const float gy = std::clamp(
                    (y + 0.5f) * tiles_y / height - 0.5f, 0.0f, static_cast<float>(tiles_y - 1));
                const auto y0 = static_cast<std::int32_t>(gy);
                const std::int32_t y1 = std::min(y0 + 1, tiles_y - 1);
                const float fy = gy - static_cast<float>(y0);

                for (std::int32_t x = 0; x < width; ++x, pixel += 3)
                {
                    const float gx = std::clamp((x + 0.5f) * tiles_x / width - 0.5f, 0.0f,
                                                static_cast<float>(tiles_x - 1));
                    const auto x0 = static_cast<std::int32_t>(gx);
                    const std::int32_t x1 = std::min(x0 + 1, tiles_x - 1);
                    const float fx = gx - static_cast<float>(x0);
                    const std::uint8_t v = value_[static_cast<std::size_t>(y * width + x)];
                    const float mapped =
                        (1 - fy) * ((1 - fx) * table_of(x0, y0, v) + fx * table_of(x1, y0, v)) +
                        fy * ((1 - fx) * table_of(x0, y1, v) + fx * table_of(x1, y1, v));

                    HSVPixel hsv = to_hsv(RGBPixel{pixel[0], pixel[1], pixel[2]});
                    hsv.value = Detail::clamp_byte(mapped);
                    const RGBPixel rgb = to_rgb(hsv);
                    pixel[0] = rgb.red;
                    pixel[1] = rgb.green;
                    pixel[2] = rgb.blue;
                }
            }

            return Status();
        });
    }
} // namespace SushiAI::Vision::Imaging
