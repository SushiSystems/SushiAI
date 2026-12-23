/**************************************************************************/
/* resize.cpp                                                             */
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
 * @file resize.cpp
 * @brief Implements the resizes of an 8-bit image and the training-load size rule.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/resize.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>

#include <SushiAI/failure/status.hpp>

#include "bilinear.hpp"

namespace SushiAI::Vision::Imaging
{
    namespace
    {
        /**
         * @brief Returns the source index the centre of destination index @p at falls in.
         * @pre @p source and @p destination are positive and @p at is in [0, destination).
         */
        [[nodiscard]] constexpr std::int32_t nearest_source_index(
            std::int32_t at, std::int32_t source, std::int32_t destination) noexcept
        {
            const std::int64_t index = (2 * static_cast<std::int64_t>(at) + 1) * source /
                                       (2 * static_cast<std::int64_t>(destination));

            return static_cast<std::int32_t>(std::min<std::int64_t>(index, source - 1));
        }

        /** @brief Holds the two source indices one axis blends and the weight of the second. */
        struct Neighbours
        {
            std::size_t low = 0;  /**< The index at or before the position. */
            std::size_t high = 0; /**< The index after it, clamped to the last. */
            float weight = 0.0f;  /**< The weight of high, in [0, 1). */
        };

        /**
         * @brief Returns the neighbours of destination index @p at, at position
         *        (at + 0.5) * step - 0.5 clamped to [0, source).
         */
        [[nodiscard]] Neighbours neighbours_of(std::int32_t at, double step,
                                               std::int32_t source) noexcept
        {
            const double position = std::min(std::max((at + 0.5) * step - 0.5, 0.0),
                                             static_cast<double>(source - 1));
            const std::int32_t low = static_cast<std::int32_t>(position);

            return Neighbours{static_cast<std::size_t>(low),
                              static_cast<std::size_t>(std::min(low + 1, source - 1)),
                              static_cast<float>(position - low)};
        }

        /** @brief Returns @p first moved toward @p second by @p weight. */
        [[nodiscard]] constexpr float mix_of(float first, float second, float weight) noexcept
        {
            return first + (second - first) * weight;
        }
    } // namespace

    ImageSize fit_within(ImageSize original, ImageSize target) noexcept
    {
        // For a square target the smaller ratio is target / max(height, width), exactly.
        const double ratio =
            std::min(static_cast<double>(target.height) / static_cast<double>(original.height),
                     static_cast<double>(target.width) / static_cast<double>(original.width));

        if (ratio == 1.0)
            return original;

        const double height = std::ceil(static_cast<double>(original.height) * ratio);
        const double width = std::ceil(static_cast<double>(original.width) * ratio);

        return ImageSize{
            static_cast<std::int32_t>(std::min(height, static_cast<double>(target.height))),
            static_cast<std::int32_t>(std::min(width, static_cast<double>(target.width)))};
    }

    Status resize_bilinear(ImageView source, ImageSize size, Image& destination) noexcept
    {
        check_source(source, destination, "resize_bilinear");
        SA_FAIL_IF(!is_valid_size(size), StatusCode::InvalidDescription,
                   "resize_bilinear: a destination size of {}x{} is outside [1, {}]", size.height,
                   size.width, K_MAX_IMAGE_SIDE);

        destination.reset(size, source.channels());
        Detail::resize_rows(source, size, destination.data(), destination.row_bytes());
        return Status();
    }

    void resize_bilinear_floats(const float* source, ImageSize from, std::int32_t channels,
                                ImageSize to, float* destination) noexcept
    {
        const double step_y = static_cast<double>(from.height) / to.height;
        const double step_x = static_cast<double>(from.width) / to.width;
        const std::size_t depth = static_cast<std::size_t>(channels);
        const std::size_t row = static_cast<std::size_t>(from.width) * depth;

        for (std::int32_t y = 0; y < to.height; ++y)
        {
            const Neighbours vertical = neighbours_of(y, step_y, from.height);
            const float* const top = source + vertical.low * row;
            const float* const bottom = source + vertical.high * row;
            for (std::int32_t x = 0; x < to.width; ++x)
            {
                const Neighbours across = neighbours_of(x, step_x, from.width);
                const std::size_t low = across.low * depth;
                const std::size_t high = across.high * depth;
                for (std::size_t c = 0; c < depth; ++c)
                {
                    const float upper = mix_of(top[low + c], top[high + c], across.weight);
                    const float lower = mix_of(bottom[low + c], bottom[high + c], across.weight);
                    *destination++ = mix_of(upper, lower, vertical.weight);
                }
            }
        }
    }

    void resize_nearest(ImageView source, ImageSize size, Image& destination) noexcept
    {
        check_source(source, destination, "resize_nearest");

        // reset() stops the process on a size outside the bounds of an image.
        destination.reset(size, source.channels());

        const std::size_t channels = static_cast<std::size_t>(source.channels());
        std::vector<std::size_t> offsets(static_cast<std::size_t>(size.width));
        for (std::int32_t x = 0; x < size.width; ++x)
        {
            offsets[static_cast<std::size_t>(x)] =
                static_cast<std::size_t>(nearest_source_index(x, source.width(), size.width)) *
                channels;
        }

        for (std::int32_t y = 0; y < size.height; ++y)
        {
            const std::uint8_t* const in =
                source.row(nearest_source_index(y, source.height(), size.height));
            std::uint8_t* out = destination.row(y);
            for (const std::size_t offset : offsets)
            {
                std::memcpy(out, in + offset, channels);
                out += channels;
            }
        }
    }

    Status resize_within(ImageView source, ImageSize target, Image& destination) noexcept
    {
        SA_FAIL_IF(!is_valid_size(target), StatusCode::InvalidDescription,
                   "resize_within: a target of {}x{} is outside [1, {}]", target.height,
                   target.width, K_MAX_IMAGE_SIDE);
        check_source(source, destination, "resize_within");

        const ImageSize fitted = fit_within(source.size(), target);
        destination.reset(fitted, source.channels());

        if (fitted == source.size())
        {
            std::memcpy(destination.data(), source.data(), source.byte_count());
            return Status();
        }

        Detail::resize_rows(source, fitted, destination.data(), destination.row_bytes());
        return Status();
    }
} // namespace SushiAI::Vision::Imaging
